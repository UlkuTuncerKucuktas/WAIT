import os
import statistics as st
from dataclasses import dataclass

from wait import arms, lustre, probe, ranks
from wait.layout import KIB
from wait.model import FileClass, Regime

MANIFEST_BYTES = 4 * KIB
SIDECAR_BYTES = 4 * KIB
SHARD_BYTES = 256 * KIB
# A round costs the slowest rank's read, a noisy maximum, so it takes many rounds.
ROUNDS = 200
# A floor: the sidecars must be able to absorb the whole budget.
SIDECARS_PER_RANK = 10
SHARDS_PER_RANK = 2
# Ranks span nodes, so the barrier host is the coordinator's, not loopback.
COORDINATOR = os.environ.get("WAIT_COORDINATOR", "127.0.0.1")

# Three repeats do not resolve the arm difference at thirty-two ranks.
repeats = 5

# The rank count is SLURM_NTASKS, so it is swept by submitting the job again.
@dataclass(frozen=True)
class Cell:
    arm: str
    rounds: int = ROUNDS
    sidecars_per_rank: int = SIDECARS_PER_RANK
    shards_per_rank: int = SHARDS_PER_RANK


cells = [Cell(arm) for arm in ("default", "heuristic", "size", "wait")]

# The waited-for class, then the decoy. WAIT_GRID=1 runs every promoted share of the two.
GRID = ("manifest", "sidecar")
if os.environ.get("WAIT_GRID"):
    cells = [Cell(arm) for arm in arms.grid_arms(*GRID)]


def release_ns(rounds):
    # Every rank waits for the slowest fetch.
    return sum(max(times) for times in rounds.values())


def ranks_near_max(rounds, within=0.25):
    # How many ranks sit near a round's maximum.
    counts = []
    for times in rounds.values():
        top = max(times)
        counts.append(sum(1 for t in times if t >= top * (1 - within)))
    return st.median(counts)


def spread_ratio(rounds):
    # Near one means the maximum is a cached read, no longer the fetch.
    ratios = [max(t) / st.median(t) for t in rounds.values() if st.median(t) > 0]
    return st.median(ratios) if ratios else 0.0


def typical_ns(rounds):
    # By median rank, which shows the tier without the tail.
    return sum(st.median(times) for times in rounds.values())


def budget_files(cell):
    # Room for exactly one class of manifests.
    return cell.rounds


def sidecars_per_rank(cell, world=None):
    world = ranks.world() if world is None else world
    return max(cell.sidecars_per_rank,
               -(-budget_files(cell) // world))       # ceil, so no spill


def file_classes(cell):
    # The manifest is read once but gates every rank; a count ranking prefers the sidecar.
    return (FileClass("manifest", MANIFEST_BYTES, accesses=1,
                      ranks_coupled=ranks.world(), synchronized=True,
                      regime=Regime.BLOCKING, count=cell.rounds),
            FileClass("sidecar", SIDECAR_BYTES, accesses=cell.rounds,
                      ranks_coupled=1, synchronized=False,
                      regime=Regime.BLOCKING,
                      count=sidecars_per_rank(cell) * ranks.world()),
            FileClass("shard", SHARD_BYTES, accesses=cell.rounds,
                      ranks_coupled=1, synchronized=False,
                      regime=Regime.BLOCKING,
                      count=cell.shards_per_rank * ranks.world()))


def budget_bytes(cell):
    return budget_files(cell) * MANIFEST_BYTES


def plan(cell, consts=None):
    allocated = arms.allocation(cell.arm, file_classes(cell), budget_bytes(cell),
                                consts or arms.constants())
    per_rank = sidecars_per_rank(cell)
    world = ranks.world()
    return {"manifests": min(allocated.files("manifest"), cell.rounds),
            "rounds": cell.rounds,
            "sidecars_per_rank": per_rank,
            # Spread evenly over ranks, the remainder to the first, so the whole budget is spent.
            "sidecars": sidecar_split(allocated.files("sidecar"), world, per_rank)}


def sidecars_on(placing, rank):
    split = placing["sidecars"]
    return split[rank] if 0 <= rank < len(split) else 0


def sidecar_split(promoted, world, per_rank):
    world = max(1, world)
    base, extra = divmod(promoted, world)
    return [min(per_rank, base + (1 if k < extra else 0)) for k in range(world)]


def promoted_paths(cell, workdir, consts=None):
    placing = plan(cell, consts)
    paths = [manifest(workdir, r, placing) for r in range(placing["rounds"])
             if arms.is_promoted(r, placing["manifests"], placing["rounds"])]
    paths += [sidecar(workdir, rank, i, placing) for rank in range(ranks.world())
              for i in range(placing["sidecars_per_rank"])
              if arms.is_promoted(i, sidecars_on(placing, rank),
                                  placing["sidecars_per_rank"])]
    return paths


def manifest(workdir, round_index, placing):
    # One directory per layout: a per-file setstripe makes the promoted open slower.
    directory = arms.tier_dir(os.path.join(workdir, "manifests"), round_index,
                              placing["manifests"], placing["rounds"])
    return os.path.join(directory, "m%d" % round_index)


def sidecar(workdir, rank, index, placing):
    directory = arms.tier_dir(os.path.join(workdir, "sidecars", "r%d" % rank),
                              index, sidecars_on(placing, rank),
                              placing["sidecars_per_rank"])
    return os.path.join(directory, "s%d" % index)


def shard(workdir, rank, index):
    return os.path.join(workdir, "shards", "r%d" % rank, "s%d" % index)


def _fill(paths, layout, size_bytes):
    directory = os.path.dirname(paths[0])
    os.makedirs(directory, exist_ok=True)
    lustre.setstripe(directory, layout)
    probe.write_paths(paths, size_bytes)


def prepare(cell, workdir):
    consts = arms.constants()
    placing = plan(cell, consts)
    # A fresh manifest per round: a re-read would come from the page cache.
    _fill_split(workdir, "manifests", None, placing["manifests"],
                placing["rounds"],
                lambda i: manifest(workdir, i, placing), MANIFEST_BYTES, consts)
    for rank in range(ranks.world()):
        _fill_split(workdir, "sidecars", rank, sidecars_on(placing, rank),
                    placing["sidecars_per_rank"],
                    lambda i, r=rank: sidecar(workdir, r, i, placing),
                    SIDECAR_BYTES, consts)
        _fill([shard(workdir, rank, i) for i in range(cell.shards_per_rank)],
              arms.layout_for(False, consts), SHARD_BYTES)


def _fill_split(workdir, klass, rank, promoted, total, path_of, size_bytes, consts):
    base = os.path.join(workdir, klass)
    if rank is not None:
        base = os.path.join(base, "r%d" % rank)
    for directory, is_dom in arms.tier_dirs(base, promoted, total):
        os.makedirs(directory, exist_ok=True)
        lustre.setstripe(directory, arms.layout_for(is_dom, consts))
    paths = [path_of(i) for i in range(total)]
    for directory in {os.path.dirname(p) for p in paths}:
        probe.write_paths([p for p in paths if os.path.dirname(p) == directory],
                          size_bytes)


def _read(path, size_bytes):
    fd = os.open(path, os.O_RDONLY)
    os.fstat(fd)
    os.pread(fd, size_bytes, 0)
    os.close(fd)


def _read_staged(path, size_bytes):
    # DoM carries its data in the open reply, OST in the read, so the stages are timed apart.
    t0 = probe.NS()
    fd = os.open(path, os.O_RDONLY)
    t1 = probe.NS()
    os.fstat(fd)
    t2 = probe.NS()
    os.pread(fd, size_bytes, 0)
    t3 = probe.NS()
    os.close(fd)
    return t1 - t0, t2 - t1, t3 - t2


def measure(cell, workdir):
    placing = plan(cell)
    me, size = ranks.rank(), ranks.world()
    barrier = ranks.Barrier(COORDINATOR, size=size, me=me)
    barrier.wait()

    mine, stages, start = [], [], probe.NS()
    for r in range(cell.rounds):
        # Line the ranks up, or the private reads below land inside the timed read.
        barrier.wait()
        t0 = probe.NS()
        o, f, d = _fetch_round(workdir, r, placing)
        mine.append(probe.NS() - t0)
        stages.append((o, f, d))
        barrier.wait()
        # The work the gate holds up.
        for i in range(sidecars_per_rank(cell)):
            _load_one(sidecar(workdir, me, i, placing), SIDECAR_BYTES)
        for i in range(cell.shards_per_rank):
            _read(shard(workdir, me, i), SHARD_BYTES)
    phase = probe.NS() - start

    gathered = barrier.gather({"manifest_ns": mine, "phase_ns": phase,
                               "stages": stages})
    barrier.close()
    if me != 0:
        return {"ranks": size, "rank": me}

    rounds = {r: [g["manifest_ns"][r] for g in gathered] for r in range(cell.rounds)}
    release = release_ns(rounds)
    flat = [s for g in gathered for s in g["stages"]]
    return {"ranks": size,
            "open_ns": st.median([s[0] for s in flat]),
            "fstat_ns": st.median([s[1] for s in flat]),
            "read_ns": st.median([s[2] for s in flat]),
            "gate_ns": st.median([sum(s) for s in flat]),
            "barrier_release_ns": release,
            "ranks_near_max": ranks_near_max(rounds),
            "max_over_median": spread_ratio(rounds),
            "typical_ns": typical_ns(rounds),
            "core_ns": release * size,
            "phase_ns_max": max(g["phase_ns"] for g in gathered),
            "promoted_files": len(promoted_paths(cell, workdir))}


def _fetch_round(workdir, r, placing):
    return _fetch_inner(manifest(workdir, r, placing))


def _fetch_inner(path):
    return _read_staged(path, MANIFEST_BYTES)


def _load_one(path, size_bytes):
    return _load_inner(path, size_bytes)


def _load_inner(path, size_bytes):
    _read(path, size_bytes)
