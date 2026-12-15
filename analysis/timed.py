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
                "total_s": r["total_s"], "stage_s": r["stage_s"], "train_s": sum(train), "eval_s": sum(ev),
                "eval_cold_s": ev[0] - st.median(ev[1:])}
    return settings


def main():
    settings = dict(forcing(), **image())
    arm_rows, paired_rows, part_rows, forcing_rows, job_rows = [], [], [], [], []
    for setting, runs in sorted(settings.items()):
        if setting == "forcing":
            wait = runs["wait"]
            for rule in ("default", "same_layout"):
                keys = sorted(set(runs[rule]) & set(wait))
                waits = [runs[rule][k]["forcing_wait_s"] - wait[k]["forcing_wait_s"] for k in keys]
                rest = [runs[rule][k]["step_loop_s"] - runs[rule][k]["forcing_wait_s"]
                        - wait[k]["step_loop_s"] + wait[k]["forcing_wait_s"] for k in keys]
                forcing_rows.append([rule, len(keys), st.median(waits), st.median(rest)])
        else:
            wait = runs["wait"]
            for rule in OTHERS:
                keys = sorted(set(runs[rule]) & set(wait))
                diff = {m: [runs[rule][k][m] - wait[k][m] for k in keys] for m in ("total_s", "eval_cold_s", "train_s", "stage_s")}
                rest = [t - c for t, c in zip(diff["total_s"], diff["eval_cold_s"])]
                part_rows.append([setting, rule, len(keys), st.median(diff["eval_cold_s"]), st.median(diff["train_s"]),
                                  st.median(rest), min(rest), max(rest), st.median(diff["stage_s"])])
                jobs = {}
                for k, d in zip(keys, diff["total_s"]):
                    jobs.setdefault(k[0], []).append(d)
                job_rows.append([setting, rule, len(jobs), sum(1 for d in jobs.values() if st.median(d) > 0)])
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
    # Each image pair split into the cold read, the training passes and the rest of the run, with the staging
    # before the run apart (other rule minus WAIT).
    with open("out/results/image_parts.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["setting", "rule", "pairs", "cold_read_s", "train_s", "rest_s", "rest_min_s", "rest_max_s", "stage_s"])
        w.writerows(part_rows)
    # Several repeats share a job: in how many jobs is WAIT faster in the median pair.
    with open("out/results/image_jobs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["setting", "rule", "jobs", "jobs_wait_faster"])
        w.writerows(job_rows)
    # Each forcing pair split into the forcing wait and the rest of the step loop (other rule minus WAIT).
    with open("out/results/forcing_parts.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rule", "pairs", "forcing_wait_s", "rest_s"])
        w.writerows(forcing_rows)


if __name__ == "__main__":
    main()
