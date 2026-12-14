import csv
import dataclasses
import glob
import importlib
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.getcwd())
from wait import arms  # noqa: E402
from wait.model import Allocation, dom_bytes, extent_for, is_promotable  # noqa: E402

MODULES = {"s1": "wait.experiments.s1_barrier", "s2": "wait.experiments.s2_hidden",
           "s3": "wait.experiments.s3_deadline"}
METRICS = {"s1": ("barrier_release_ns",), "s2": ("phase_ns",), "s3": ("consume_ns_p50", "drop_rate")}
PERCENTS = arms.GRID_FRACTIONS


def module(scen, point):
    os.environ["WAIT_SCALE"] = "1" if scen == "s2" else str(point)
    return importlib.reload(importlib.import_module(MODULES[scen]))


def classes(scen, point):
    mod = module(scen, point)
    cell = mod.cells[0]
    if scen == "s2":
        cell = dataclasses.replace(cell, compute_ratio=point)
    return mod, cell, tuple(mod.file_classes(cell))


def load_grid():
    grid = {}
    for path in sorted(glob.glob("out/ledgers/grid_*.jsonl")):
        scen = re.match(r"grid_(s\d)_", os.path.basename(path)).group(1)
        for line in open(path):
            r = json.loads(line)
            point = r["cell_compute_ratio"] if scen == "s2" else r["scale"]
            pct = arms.parse_grid_arm(r["arm"])
            waited, decoy = module(scen, point).GRID
            grid.setdefault((scen, point), {}).setdefault((pct[waited], pct[decoy]), []).append(r)
    return grid


def cost(cs, waited, decoy, w, d, extent):
    return sum((cs[n].count * p + 50) // 100 * dom_bytes(cs[n].size_bytes, extent)
               for n, p in ((waited, w), (decoy, d)))


def cell_of(alloc, cs, waited, decoy):
    nearest = lambda frac: min(PERCENTS, key=lambda f: abs(f - frac))
    return tuple(nearest(100.0 * min(alloc.files(n), cs[n].count) / cs[n].count) for n in (waited, decoy))


def fill(order, cs, budget, extent):
    out, left = {}, budget
    for name in order:
        per = dom_bytes(cs[name].size_bytes, extent)
        take = min(cs[name].count, left // per)
        if take:
            out[name] = take
            left -= take * per
    return Allocation(out)


def main():
    consts = arms.constants()
    extent = extent_for(consts.inline_limit_bytes)
    grid = load_grid()
    profile = {}
    for r in csv.DictReader(open("out/profiles/constructed.csv")):
        profile[(r["scenario"], float(r["point"]), r["class"])] = r

    grid_rows, rule_rows = [], []
    for (scen, point), cells in sorted(grid.items()):
        mod, cell, cls = classes(scen, point)
        cs = {c.name: c for c in cls}
        waited, decoy = mod.GRID
        value = {}
        for (w, d), got in sorted(cells.items()):
            for metric in METRICS[scen]:
                vals = [g[metric] for g in got]
                value[(w, d, metric)] = st.median(vals)
                grid_rows.append([scen, point, waited, decoy, w, d, metric, len(vals), value[(w, d, metric)],
                                  cost(cs, waited, decoy, w, d, extent)])

        budget = mod.budget_bytes(cell)
        eligible = [c for c in cs if is_promotable(cs[c].size_bytes, consts.inline_limit_bytes)
                    and (scen, float(point), c) in profile]
        prof = {c: profile[(scen, float(point), c)] for c in eligible}
        orders = {"counts": sorted(eligible, key=lambda c: (-float(prof[c]["opens_per_file"]), cs[c].size_bytes)),
                  "tpb": sorted(eligible, key=lambda c: -float(prof[c]["ns_per_byte"]))}
        picks = {"default": arms.allocation("default", cls, budget, consts),
                 "size": arms.allocation("size", cls, budget, consts),
                 "counts": fill(orders["counts"], cs, budget, extent),
                 "tpb": fill(orders["tpb"], cs, budget, extent),
                 "wait": arms.allocation("wait", cls, budget, consts)}
        fits = [k for k in cells if cost(cs, waited, decoy, k[0], k[1], extent) <= budget]
        primary = METRICS[scen][0]
        picked = {rule: cell_of(alloc, cs, waited, decoy) for rule, alloc in picks.items()}
        picked["oracle"] = min(fits, key=lambda k: value[(k[0], k[1], primary)])
        for rule, (w, d) in picked.items():
            rule_rows.append([scen, point, rule, w, d, cost(cs, waited, decoy, w, d, extent), budget]
                             + [value[(w, d, m)] for m in METRICS[scen]] + [""] * (2 - len(METRICS[scen])))

    with open("out/results/grid.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scenario", "point", "waited", "decoy", "waited_pct", "decoy_pct", "metric", "n",
                    "median", "dom_bytes"])
        w.writerows(grid_rows)
    with open("out/results/constructed.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scenario", "point", "rule", "waited_pct", "decoy_pct", "dom_bytes", "budget_bytes",
                    "time_ns", "drop_rate"])
        w.writerows(rule_rows)


def s1_budget():
    # The heuristic arm promotes the sidecars, which is what Counts picks.
    by = {}
    for path in sorted(glob.glob("out/ledgers/s1_budget_*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            by.setdefault((r["scale"], r["arm"]), []).append(r)
    names = {"default": "default", "size": "size", "heuristic": "counts", "wait": "wait"}
    with open("out/results/s1_budget.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ranks", "rule", "repeats", "promoted_files", "time_ns"])
        for (ranks, arm), got in sorted(by.items()):
            w.writerow([ranks, names[arm], len(got), st.median(g["promoted_files"] for g in got),
                        st.median(g["barrier_release_ns"] for g in got)])


def s3_drops():
    # The grid cell of each rule's placement, the same runs as its time per unit.
    picked = {r["rule"]: (int(r["waited_pct"]), int(r["decoy_pct"]))
              for r in csv.DictReader(open("out/results/constructed.csv")) if r["scenario"] == "s3"}
    cells = load_grid()[("s3", 32)]
    with open("out/results/s3_drops.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rule", "repeats", "units", "dropped", "consume_ns_p50", "window_ns_p50"])
        for rule in ("counts", "default", "size", "wait"):
            got = cells[picked[rule]]
            w.writerow([rule, len(got), sum(g["units"] for g in got), sum(g["dropped"] for g in got),
                        st.median(g["consume_ns_p50"] for g in got), st.median(g["budget_ns_p50"] for g in got)])


def s3_profile_check():
    # The profiled Default runs against plain Default runs of the same day.
    with open("out/results/s3_profile_check.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "cells", "units", "dropped", "consume_ns_p50", "window_ns_p50"])
        for run in ("profile", "plain"):
            got = [r for r in map(json.loads, open("out/ledgers/%s_s3_32.jsonl" % run)) if r["arm"] == "default"]
            w.writerow([run, len(got), sum(g["units"] for g in got), sum(g["dropped"] for g in got),
                        st.median(g["consume_ns_p50"] for g in got), st.median(g["budget_ns_p50"] for g in got)])


if __name__ == "__main__":
    main()
    s1_budget()
    s3_drops()
    s3_profile_check()
