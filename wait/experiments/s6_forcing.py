import collections
import hashlib
import json
import os
import statistics as st
import threading
from dataclasses import dataclass

from wait import advisor, arms, lustre, menu, probe, ranks
from wait.layout import MIB
from wait.model import FileClass, Regime

KIB = 1024
FORCING_BYTES = 4 * MIB
COORDINATOR = os.environ.get("WAIT_COORDINATOR", "127.0.0.1")
ARMS = ("default_home", "default_disk", "size", "counts_profile", "tpb", "slowest_rank",
        "wait_menu", "allflash")
PROFILE_ARMS = ("counts_profile", "tpb", "slowest_rank")
PICKS = os.environ.get("WAIT_S6_PICKS", "out/inputs/forcing_picks.json")

repeats = 7


def _env(name, default):
    return type(default)(os.environ.get(name) or default)


@dataclass(frozen=True)
class Cell:
    arm: str
    steps: int = 100
    chunk_kib: int = 64
    chunk_mib_per_rank: int = 25
    depth: int = 8
    compute_ms: int = 50
    budget_pct: int = 100


def _cells():
    common = dict(steps=_env("WAIT_S6_STEPS", 100), chunk_kib=_env("WAIT_S6_CHUNK_KIB", 64),
                  chunk_mib_per_rank=_env("WAIT_S6_CHUNK_MIB_PER_RANK", 25),
                  depth=_env("WAIT_S6_DEPTH", 8), compute_ms=_env("WAIT_S6_COMPUTE_MS", 50),
                  budget_pct=_env("WAIT_S6_BUDGET_PCT", 100))
    names = (os.environ.get("WAIT_S6_ARMS") or " ".join(ARMS)).split()
    for a in names:
        if a not in ARMS:
            raise ValueError("unknown S6 arm %r" % a)
    return [Cell(a, **common) for a in names]


cells = _cells()


def chunk_bytes(cell):
    return cell.chunk_kib * KIB


def chunks_per_rank(cell):
    return max(1, cell.chunk_mib_per_rank * MIB // chunk_bytes(cell))


def file_classes(cell, world=None):
    world = ranks.world() if world is None else world
    return (FileClass("forcing", FORCING_BYTES, accesses=1, ranks_coupled=world,
                      synchronized=True, regime=Regime.BLOCKING, count=cell.steps),
            FileClass("chunk", chunk_bytes(cell), accesses=1, ranks_coupled=1,
                      synchronized=False, regime=Regime.HIDDEN,
                      count=chunks_per_rank(cell) * world))


def budgets(cell):
    return {"mdt": 0, "flash": cell.steps * FORCING_BYTES * cell.budget_pct // 100, "disk": None}


def _profile_pick(cell):
    with open(PICKS) as fh:
        picks = json.load(fh)
    key = str(cell.chunk_kib)
    if key not in picks:
        raise KeyError("no profile picks for chunk %s KiB in %s" % (key, PICKS))
    return picks[key][cell.arm]


def allocation(cell, consts=None, world=None):
    consts = consts or arms.constants()
    classes = file_classes(cell, world)
    if cell.arm == "default_home":
        return menu.MenuAllocation({}, baseline="default")
    if cell.arm == "default_disk":
        return menu.MenuAllocation({}, baseline="disk")
    if cell.arm == "allflash":
        return menu.MenuAllocation({}, baseline="flash")
    if cell.arm == "size":
        return menu.size_placement(classes, budgets(cell), consts, tiers=("flash",))
    if cell.arm == "wait_menu":
        return menu.allocate_menu(classes, budgets(cell), consts,
                                  menu.load_costs(condition="delayed"), placements=("flash",))
    if cell.arm in PROFILE_ARMS:
        pick = _profile_pick(cell)
        by = {c.name: c for c in classes}
        order = [by[pick]] + [c for c in classes if c.name != pick]
        left, placed = budgets(cell)["flash"], {}
        for c in order:
            n = min(c.count, left // c.size_bytes)
            if n:
                placed[c.name] = {"flash": n}
                left -= n * c.size_bytes
        return menu.MenuAllocation(placed, baseline="disk")
    raise ValueError("unknown arm %r" % cell.arm)


def plan(cell, consts=None, world=None):
    world = ranks.world() if world is None else world
    alloc = allocation(cell, consts, world)
    return {c.name: alloc.full(c) for c in file_classes(cell, world)}


def _assign(full, count):
    order = sorted(full.items(), key=lambda kv: kv[0])
    names = [None] * count
    free = list(range(count))
    for p, n in order[:-1] if len(order) > 1 else []:
        pick = [free[i] for i in range(len(free)) if arms.is_promoted(i, n, len(free))]
        for i in pick:
            names[i] = p
        free = [i for i in free if names[i] is None]
    last = order[-1][0] if order else "default"
    for i in free:
        names[i] = last
    return names


def forcing_path(workdir, t, where):
    return os.path.join(workdir, "forcing", where[t], "f%d" % t)


def chunk_path(workdir, rank, i, where, per):
    return os.path.join(workdir, "chunks", "r%d" % rank, where[rank * per + i], "c%d" % i)


def _layout(placement, consts):
    return None if placement == "default" else menu.layout_of(placement, consts)


def _write(paths, size_bytes, consts):
    by_dir = {}
    for p in paths:
        by_dir.setdefault(os.path.dirname(p), []).append(p)
    for d, ps in sorted(by_dir.items()):
        os.makedirs(d, exist_ok=True)
        lay = _layout(os.path.basename(d), consts)
        if lay is not None:
            lustre.setstripe(d, lay)
        probe.write_paths(ps, size_bytes)


def prepare(cell, workdir):
    consts = arms.constants()
    world = ranks.world()
    placing = plan(cell, consts, world)
    per = chunks_per_rank(cell)
    fw = _assign(placing["forcing"], cell.steps)
    cw = _assign(placing["chunk"], per * world)
    _write([forcing_path(workdir, t, fw) for t in range(cell.steps)], FORCING_BYTES, consts)
    _write([chunk_path(workdir, k, i, cw, per) for k in range(world) for i in range(per)],
           chunk_bytes(cell), consts)
    lustre.flush(workdir)


def _read(path, size_bytes):
    t0 = probe.NS()
    fd = os.open(path, os.O_RDONLY)
    os.fstat(fd)
    got = 0
    while got < size_bytes:
        b = os.pread(fd, min(MIB, size_bytes - got), got)
        if not b:
            break
        got += len(b)
    os.close(fd)
    return probe.NS() - t0


class Prefetcher:

    def __init__(self, paths, size_bytes, depth):
        self.paths, self.size, self.depth = paths, size_bytes, depth
        self.done = [None] * len(paths)
        self.cv = threading.Condition()
        self.consumed = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        for i, p in enumerate(self.paths):
            with self.cv:
                while i >= self.consumed + self.depth:
                    self.cv.wait()
            ns = _read(p, self.size)
            with self.cv:
                self.done[i] = ns
                self.cv.notify_all()

    def take(self, i):
        t0 = probe.NS()
        with self.cv:
            while self.done[i] is None:
                self.cv.wait()
            self.consumed = max(self.consumed, i + 1)
            self.cv.notify_all()
        return probe.NS() - t0


_BUF = b"\x5a" * MIB


def _calibrate(target_ms):
    n, t0 = 0, probe.NS()
    while probe.NS() - t0 < 200e6:
        hashlib.sha256(_BUF).digest()
        n += 1
    per = (probe.NS() - t0) / n
    return max(0, int(round(target_ms * 1e6 / per)))


def compute(n):
    # sha256 releases the GIL, so the prefetch thread runs during the compute.
    for _ in range(n):
        hashlib.sha256(_BUF).digest()


def predicted_saving_ns(placing, costs):
    # Saving against everything on disk. Chunks are hidden and save nothing.
    gain = menu.cost_ns(costs, "disk", FORCING_BYTES) - menu.cost_ns(costs, "flash", FORCING_BYTES)
    return placing["forcing"].get("flash", 0) * gain


def granted_pools(workdir):
    out = {}
    for root, _dirs, files in os.walk(workdir):
        if files and os.path.basename(root) in ("default", "disk", "flash"):
            g = lustre.getstripe(os.path.join(root, sorted(files)[0]))
            top = os.path.relpath(root, workdir).split(os.sep)[0]
            key = "%s/%s" % (top, os.path.basename(root))
            pools = sorted({c.pool or "" for c in g.components})
            out.setdefault(key, collections.Counter())[",".join(pools)] += 1
    return {k: dict(v) for k, v in out.items()}


def measure(cell, workdir):
    consts = arms.constants()
    me, size = ranks.rank(), ranks.world()
    placing = plan(cell, consts, size)
    per = chunks_per_rank(cell)
    fw = _assign(placing["forcing"], cell.steps)
    cw = _assign(placing["chunk"], per * size)
    mine = [chunk_path(workdir, me, i, cw, per) for i in range(per)]
    # chunk i is needed at step i * steps // per
    need = collections.defaultdict(list)
    for i in range(per):
        need[i * cell.steps // per].append(i)
    fixed = os.environ.get("WAIT_S6_HASHES")
    n_hash = int(fixed) if fixed else _calibrate(cell.compute_ms)
    barrier = ranks.Barrier(COORDINATOR, size=size, me=me)
    barrier.wait()
    pf = Prefetcher(mine, chunk_bytes(cell), cell.depth)
    forcing_ns, wait_ns, stall_ns, comp_ns, stall0_ns = [], [], 0, 0, 0
    start = probe.NS()
    for t in range(cell.steps):
        for i in need.get(t, ()):
            x = pf.take(i)
            stall_ns += x
            if t == 0:
                stall0_ns += x
        barrier.wait()
        t0 = probe.NS()
        if me == 0:
            forcing_ns.append(_read(forcing_path(workdir, t, fw), FORCING_BYTES))
        barrier.wait()
        wait_ns.append(probe.NS() - t0)
        c0 = probe.NS()
        compute(n_hash)
        comp_ns += probe.NS() - c0
    run_ns = probe.NS() - start
    pf.thread.join()
    gathered = barrier.gather({"run_ns": run_ns, "wait_ns": sum(wait_ns), "stall_ns": stall_ns, "stall0_ns": stall0_ns,
                               "compute_ns": comp_ns, "chunk_ns": pf.done,
                               "forcing_ns": forcing_ns, "n_hash": n_hash})
    barrier.close()
    if me != 0:
        return {"ranks": size, "rank": me}
    chunk_all = [x for g in gathered for x in g["chunk_ns"]]
    stall = [g["stall_ns"] for g in gathered]
    run = [g["run_ns"] for g in gathered]
    with open(os.path.join(workdir, "provenance.json")) as fh:
        written = json.load(fh)["written_ns"]
    return {"ranks": size,
            "age_s": round((probe.now_ns() - written) / 1e9, 1),
            "delay_s": int(os.environ.get("WAIT_PREP_DELAY_S", "0")),
            "base_root": os.environ.get("WAIT_BASE_ROOT", ""),
            "steps": cell.steps, "chunk_kib": cell.chunk_kib, "chunks_per_rank": per,
            "depth": cell.depth, "compute_ms": cell.compute_ms, "budget_pct": cell.budget_pct,
            "placed": placing,
            "granted": granted_pools(workdir),
            "predicted_saving_vs_disk_ns": {c: predicted_saving_ns(placing, menu.load_costs(condition=c))
                                            for c in ("fresh", "delayed")},
            "run_ns_max": max(run),
            "run_ns_median": st.median(run),
            "forcing_wait_ns_rank0": gathered[0]["wait_ns"],
            "forcing_read_ns_sum": sum(gathered[0]["forcing_ns"]),
            "forcing_read_ns_p50": st.median(gathered[0]["forcing_ns"]),
            "stall_ns_max": max(stall),
            "stall_ns_median": st.median(stall),
            "stall_share_max": max(s / r for s, r in zip(stall, run)),
            "stall_startup_ns_max": max(g["stall0_ns"] for g in gathered),
            "stall_steady_share_max": max((g["stall_ns"] - g["stall0_ns"]) / g["run_ns"]
                                          for g in gathered),
            "compute_ns_median": st.median(g["compute_ns"] for g in gathered),
            "n_hash_median": st.median(g["n_hash"] for g in gathered),
            "n_hash_fixed": bool(os.environ.get("WAIT_S6_HASHES")),
            "chunk_read_ns_p50": st.median(chunk_all),
            "chunk_read_ns_sum_max": max(sum(g["chunk_ns"]) for g in gathered)}
