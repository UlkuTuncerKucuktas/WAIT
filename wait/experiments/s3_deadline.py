import os
import statistics as st
from dataclasses import dataclass

from wait import arms, lustre, probe, ranks
from wait.layout import KIB
from wait.model import FileClass, Regime

UNITS = 40
# Files per class per unit, split across the producers.
FILES_PER_UNIT = 32
FILE_BYTES = 4 * KIB
# More producers shorten a unit, but one lfs spawn per file keeps it near FILES_PER_UNIT ms.
PRODUCERS = 16
# Re-read for reporting, so a count ranking prefers them. Only the first read leaves the page cache.
STATISTICS_READS = 8
COORDINATOR = os.environ.get("WAIT_COORDINATOR", "127.0.0.1")

# At three repeats the miss rate varies by more than the arm difference.
repeats = 7

CLASSES = ("index", "statistics")


@dataclass(frozen=True)
class Cell:
    arm: str
    units: int = UNITS


cells = [Cell(arm) for arm in ("default", "heuristic", "size", "wait")]

# The waited-for class, then the decoy. WAIT_GRID=1 runs every promoted share of the two.
GRID = ("index", "statistics")
if os.environ.get("WAIT_GRID"):
    cells = [Cell(arm) for arm in arms.grid_arms(*GRID)]


def role(nodeid, localid):
    # Producers on one node and the consumer on another, so the reader is never the writer.
    if nodeid == 0 and localid < PRODUCERS:
        return "producer"
    if nodeid == 1 and localid == 0:
        return "consumer"
    return "idle"


def file_classes(cell):
    count = FILES_PER_UNIT * cell.units
    # Both couple every rank: the producers sit at the closing barrier while the consumer reads.
    coupled = max(2, ranks.world())
    return (FileClass("index", FILE_BYTES, accesses=1, ranks_coupled=coupled,
                      synchronized=True, regime=Regime.DEADLINE, count=count),
            FileClass("statistics", FILE_BYTES, accesses=STATISTICS_READS,
                      ranks_coupled=coupled, synchronized=True,
                      regime=Regime.BLOCKING, count=count))


def budget_bytes(cell):
    return FILES_PER_UNIT * cell.units * FILE_BYTES


def plan(cell, consts=None):
    counts = arms.promoted_counts(cell.arm, file_classes(cell), budget_bytes(cell),
                                  consts or arms.constants())
    return {"counts": counts, "per": per_producer(cell),
            "total": cell.units * FILES_PER_UNIT}


def path_for(workdir, name, unit, producer, index, placing):
    at = unit * FILES_PER_UNIT + producer * placing["per"] + index
    directory = arms.tier_dir(os.path.join(workdir, name), at,
                              placing["counts"].get(name, 0), placing["total"])
    return os.path.join(directory, "u%d_p%d_%d" % (unit, producer, index))


def per_producer(cell):
    return FILES_PER_UNIT // PRODUCERS


def prepare(cell, workdir):
    consts = arms.constants()
    placing = plan(cell, consts)
    for name in CLASSES:
        for directory, promoted in arms.tier_dirs(
                os.path.join(workdir, name),
                placing["counts"].get(name, 0), placing["total"]):
            os.makedirs(directory, exist_ok=True)
            lustre.setstripe(directory, arms.layout_for(promoted, consts))


def _emit(cell, workdir, unit, producer):
    written = []
    placing = plan(cell)
    for name in CLASSES:
        paths = [path_for(workdir, name, unit, producer, i, placing)
                 for i in range(per_producer(cell))]
        probe.write_paths(paths, FILE_BYTES)
        written += paths
    # A unit is published once it is flushed, not when the buffered write returns.
    lustre.flush_paths(written)


def _consume(cell, workdir, unit, budget_ns, placing):
    # The budget is the producer's time for the unit. A unit past it is dropped.
    started, staged = probe.NS(), []
    for p in range(PRODUCERS):
        for i in range(per_producer(cell)):
            if budget_ns and probe.NS() - started > budget_ns:
                return staged, True          # dropped: the rest is worthless
            staged.append(probe.read_staged(
                path_for(workdir, "index", unit, p, i, placing), FILE_BYTES))
    # A read that starts inside the window and ends outside it is late.
    return staged, bool(budget_ns and probe.NS() - started > budget_ns)


def _report(cell, workdir, unit, placing):
    for _pass in range(STATISTICS_READS):
        for p in range(PRODUCERS):
            for i in range(per_producer(cell)):
                probe.read_staged(
                    path_for(workdir, "statistics", unit, p, i, placing),
                    FILE_BYTES)


def measure(cell, workdir):
    placing = plan(cell)
    me, size = ranks.rank(), ranks.world()
    nodeid = int(os.environ.get("SLURM_NODEID", "0"))
    localid = int(os.environ.get("SLURM_LOCALID", "0"))
    mine = role(nodeid, localid)
    barrier = ranks.Barrier(COORDINATOR, size=size, me=me)

    produce, consume, staged, dropped, budgets = [], [], [], [], []
    barrier.wait()
    for unit in range(cell.units):
        start = probe.NS()
        if mine == "producer":
            _emit(cell, workdir, unit, localid)
            produce.append(probe.NS() - start)
        # The release carries how long the unit took to make, which is the consumer's window.
        budget = barrier.broadcast(produce[-1] if mine == "producer" and me == 0
                                   else 0)
        if mine == "consumer":
            # The window the consumer was handed, not the slowest producer's time.
            budgets.append(budget)
            t0 = probe.NS()
            got, missed = _consume(cell, workdir, unit, budget, placing)
            consume.append(probe.NS() - t0)
            staged += got
            dropped.append(missed)
            if not missed:
                _report(cell, workdir, unit, placing)
        barrier.wait()

    gathered = barrier.gather({"role": mine, "produce_ns": produce,
                               "consume_ns": consume, "dropped": dropped,
                               "budget_ns": budgets,
                               "staged": [(s["open_ns"], s["fstat_ns"],
                                           s["first_read_ns"]) for s in staged]})
    barrier.close()
    if me:
        return {"role": mine}

    producers = [g for g in gathered if g["role"] == "producer"]
    consumer = next(g for g in gathered if g["role"] == "consumer")
    # A unit published late is late on the write path, so the producers' time is reported apart.
    slowest = [max(g["produce_ns"][u] for g in producers)
               for u in range(cell.units)]
    flat = consumer["staged"]
    # Every class, so this source does not name the promoted one.
    on_mdt = {name: lustre.getstripe(
        path_for(workdir, name, 0, 0, 0, placing)).is_dom for name in CLASSES}
    consts = arms.constants()
    classes, budget = file_classes(cell), budget_bytes(cell)
    return {"ranks": size,
            # Every unit, cut off at the window for the dropped ones.
            "consume_ns": consumer["consume_ns"],
            "units": cell.units,
            "dropped": sum(consumer["dropped"]),
            "drop_rate": sum(consumer["dropped"]) / len(consumer["dropped"]),
            "produce_ns": slowest,
            "consume_ns_p50": st.median(consumer["consume_ns"]),
            "consume_ns_p90": probe.nearest_rank(consumer["consume_ns"], 0.90),
            "produce_ns_p50": st.median(slowest),
            "produce_ns_p90": probe.nearest_rank(slowest, 0.90),
            "budget_ns": consumer["budget_ns"],
            "budget_ns_p50": st.median(consumer["budget_ns"]),
            "open_ns": st.median([s[0] for s in flat]),
            "fstat_ns": st.median([s[1] for s in flat]),
            "read_ns": st.median([s[2] for s in flat]),
            "on_mdt": on_mdt,
            "predicted_ns": arms.predicted_value_ns(cell.arm, classes, budget, consts),
            "baselines": arms.baseline_decisions(classes, budget, consts),
            "promoted_files": sum(placing["counts"].values()),
            "promoted_by_class": placing["counts"]}
