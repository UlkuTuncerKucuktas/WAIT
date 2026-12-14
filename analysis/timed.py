import csv
import glob
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.getcwd())
from analysis.stats import bootstrap_median_ci, holm, wilcoxon_exact  # noqa: E402

RULES = {"default_home": "default", "size": "size", "counts": "counts", "counts_profile": "counts",
         "tpb": "tpb", "wait_menu": "wait"}
OTHERS = ("default", "size", "counts", "tpb")


def forcing():
    # A repeat counts when the disk check before it read its 1024 files in under 30 s.
    runs = {}
    for path in glob.glob("out/ledgers/forcing_probe_*_probe.jsonl"):
        if json.load(open(path))["sum_ns"] > 30e9:
            continue
        for line in open(path.replace("_probe.jsonl", ".jsonl")):
            r = json.loads(line)
            runs.setdefault(RULES[r["arm"]], {})[(r["slurm_job"], r["repeat"])] = {
                "step_loop_s": r["run_ns_max"] / 1e9, "forcing_wait_s": r["forcing_wait_ns_rank0"] / 1e9,
                "forcing_read_ms": r["forcing_read_ns_p50"] / 1e6, "stall_share": r["stall_share_max"]}
    # Size, Counts and Time per byte all put the chunks on flash and the forcing file on disk.
    runs["same_layout"] = {k: {m: st.median(runs[rule][k][m] for rule in ("size", "counts", "tpb"))
                               for m in runs["size"][k]} for k in runs["size"]}
    return {"forcing": runs}


def image():
    settings = {}
    for path in glob.glob("out/ledgers/image_tiny_*.jsonl") + glob.glob("out/ledgers/image_mobilenet_*.jsonl"):
        for line in open(path):
            r = json.loads(line)
            if r["arm"] not in RULES:
                continue
            train, ev = r["rank0_train_s"], r["rank0_eval_release_s"]
            settings.setdefault("image_" + r["model"], {}).setdefault(RULES[r["arm"]], {})[(r["slurm_job"], r["repeat"])] = {
                "total_s": r["total_s"], "train_s": sum(train), "eval_s": sum(ev),
                "eval_cold_s": ev[0] - st.median(ev[1:])}
    return settings


def main():
    settings = dict(forcing(), **image())
    arm_rows, paired_rows = [], []
    for setting, runs in sorted(settings.items()):
        main_metric = "step_loop_s" if setting == "forcing" else "total_s"
        for rule in OTHERS + ("wait",):
            got = list(runs[rule].values())
            for metric in got[0]:
                vals = [g[metric] for g in got]
                arm_rows.append([setting, rule, metric, len(vals), st.median(vals), min(vals), max(vals)])
        wait = runs["wait"]
        default_median = st.median(g[main_metric] for g in runs["default"].values())
        others = ("default", "same_layout") if setting == "forcing" else OTHERS
        diffs = []
        for rule in others:
            keys = sorted(set(runs[rule]) & set(wait))
            diffs.append([runs[rule][k][main_metric] - wait[k][main_metric] for k in keys])
        ps = [wilcoxon_exact(d) for d in diffs]
        for rule, d, p, p_holm in zip(others, diffs, ps, holm(ps)):
            lo, hi = bootstrap_median_ci(d)
            med = st.median(d)
            paired_rows.append([setting, main_metric, rule, len(d), sum(1 for x in d if x > 0), med, lo, hi,
                                default_median, 100 * med / default_median, 100 * lo / default_median,
                                100 * hi / default_median, p, p_holm])
    with open("out/results/timed_arms.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["setting", "rule", "metric", "runs", "median", "min", "max"])
        w.writerows(arm_rows)
    with open("out/results/timed_paired.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["setting", "metric", "rule", "pairs", "wait_faster", "saving", "ci95_lo", "ci95_hi",
                    "default_median", "saving_pct", "ci95_lo_pct", "ci95_hi_pct", "wilcoxon_p", "holm_p"])
        w.writerows(paired_rows)


def reading():
    # Sonnet's wrong reading of the image pipeline, timed beside Default and WAIT.
    runs = {}
    for path in glob.glob("out/ledgers/image_reading_*.jsonl"):
        for line in open(path):
            r = json.loads(line)
            runs.setdefault(r["arm"], {})[(r["slurm_job"], r["repeat"])] = r["total_s"]
    pairs = [("default_home", "wait_menu"), ("reading_sonnet", "wait_menu"), ("default_home", "reading_sonnet")]
    diffs = [[runs[a][k] - runs[b][k] for k in sorted(runs[b])] for a, b in pairs]
    ps = [wilcoxon_exact(d) for d in diffs]
    with open("out/results/image_reading.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["slower", "faster", "pairs", "faster_wins", "saving_s", "ci95_lo", "ci95_hi",
                    "slower_median_s", "faster_median_s", "wilcoxon_p", "holm_p"])
        for (a, b), d, p, p_holm in zip(pairs, diffs, ps, holm(ps)):
            lo, hi = bootstrap_median_ci(d)
            w.writerow([a, b, len(d), sum(1 for x in d if x > 0), st.median(d), lo, hi,
                        st.median(runs[a].values()), st.median(runs[b].values()), p, p_holm])


if __name__ == "__main__":
    main()
    reading()
