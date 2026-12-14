import multiprocessing
import os
import statistics as st
from dataclasses import dataclass

from wait import arms, lustre, probe
from wait.layout import KIB
from wait.model import FileClass, Regime

ITEMS = 300
# Below the inline limit, or the advisor declines both classes.
ITEM_BYTES = 64 * KIB
# About one 64 KiB cold read here. Compute is a multiple of it.
NOMINAL_READ_S = 0.00106
PREFETCH_DEPTH = 8
# Two ratios as a robustness check: the prefetcher does not under-run at either.
RATIOS = (2.0, 0.5)

# At three repeats, ranges fail to overlap by chance one time in ten.
repeats = 5


# Named for what they hold, so the names do not give the regime away.
CLASSES = ("tiles", "masks")


@dataclass(frozen=True)
class Cell:
    arm: str
    compute_ratio: float
    items: int = ITEMS


cells = [Cell(arm, ratio) for ratio in RATIOS
         for arm in ("default", "heuristic", "size", "wait")]

# The waited-for class, then the decoy. WAIT_GRID=1 runs every promoted share of the two.
GRID = ("masks", "tiles")
if os.environ.get("WAIT_GRID"):
    cells = [Cell(arm, ratio) for ratio in RATIOS for arm in arms.grid_arms(*GRID)]


def file_classes(cell):
    # Same size, count and accesses: they differ only in whether anything waits on them.
    return (FileClass("tiles", ITEM_BYTES, accesses=1, ranks_coupled=1,
                      synchronized=False, regime=Regime.HIDDEN, count=cell.items),
            FileClass("masks", ITEM_BYTES, accesses=1, ranks_coupled=1,
                      synchronized=False, regime=Regime.BLOCKING, count=cell.items))


def plan(cell, consts=None):
    counts = arms.promoted_counts(cell.arm, file_classes(cell), budget_bytes(cell),
                                  consts or arms.constants())
    return {"counts": counts, "total": cell.items}


def path_for(workdir, name, index, layout_plan):
    directory = arms.tier_dir(os.path.join(workdir, name), index,
                              layout_plan["counts"].get(name, 0), layout_plan["total"])
    return os.path.join(directory, "i%d" % index)


def budget_files(cell):
    return cell.items


def budget_bytes(cell):
    # Room for exactly one class.
    return cell.items * ITEM_BYTES


def prepare(cell, workdir):
    consts = arms.constants()
    layout_plan = plan(cell, consts)
    for name in CLASSES:
        for directory, promoted in arms.tier_dirs(
                os.path.join(workdir, name), layout_plan["counts"].get(name, 0), cell.items):
            os.makedirs(directory, exist_ok=True)
            lustre.setstripe(directory, arms.layout_for(promoted, consts))
        probe.write_paths([path_for(workdir, name, i, layout_plan)
                           for i in range(cell.items)], ITEM_BYTES)


def _producer_loop(workdir, items, q, layout_plan):
    # A process, not a thread, so the reads overlap the main loop's compute.
    for i in range(items):
        probe.read_staged(path_for(workdir, "tiles", i, layout_plan),
                          ITEM_BYTES)
        q.put(i)


def measure(cell, workdir):
    layout_plan = plan(cell)
    q = multiprocessing.Queue(maxsize=PREFETCH_DEPTH)
    helper_proc = multiprocessing.Process(
        target=_producer_loop, args=(workdir, cell.items, q, layout_plan))
    compute_s = cell.compute_ratio * NOMINAL_READ_S

    waits, gated, timings = [], [], []
    helper_proc.start()
    start = probe.NS()
    for i in range(cell.items):
        # Time spent waiting on the prefetcher; near zero means the class was hidden.
        t0 = probe.NS()
        q.get()
        waits.append(probe.NS() - t0)
        t1 = probe.NS()
        timings.append(probe.read_staged(
            path_for(workdir, "masks", i, layout_plan), ITEM_BYTES))
        gated.append(probe.NS() - t1)
        probe.sleep_seconds(compute_s)
    phase = probe.NS() - start
    helper_proc.join()

    # Every class, so this source does not name the promoted one.
    on_mdt = {name: lustre.getstripe(
        path_for(workdir, name, 0, layout_plan)).is_dom
        for name in CLASSES}
    queue_wait, gated_total = sum(waits), sum(gated)
    measured_read_s = (gated_total / len(gated)) / 1e9 if gated else 0.0
    return {"phase_ns": phase,
            "compute_s": compute_s,
            "measured_read_s": measured_read_s,
            "achieved_ratio": compute_s / measured_read_s if measured_read_s else 0.0,
            "tiles_stall_ns": queue_wait,
            "masks_stall_ns": gated_total,
            "tiles_stall_share": queue_wait / phase if phase else 0.0,
            "masks_stall_share": gated_total / phase if phase else 0.0,
            "open_ns": st.median([s["open_ns"] for s in timings]),
            "fstat_ns": st.median([s["fstat_ns"] for s in timings]),
            "read_ns": st.median([s["first_read_ns"] for s in timings]),
            "on_mdt": on_mdt,
            "promoted_files": sum(layout_plan["counts"].values()),
            "promoted_by_class": layout_plan["counts"]}
