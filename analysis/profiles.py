import collections
import csv
import glob
import json
import os
import re
import subprocess

PARSER = os.path.expanduser("~/opt/darshan-3.5.0/bin/darshan-parser")
LOGS = os.path.expandvars("/arf/scratch/$USER/darshan_logs")
# Darshan does not see fstat on this system, so the meta time leaves it out.
TIME = ("POSIX_F_READ_TIME", "POSIX_F_WRITE_TIME", "POSIX_F_META_TIME")
BYTES = ("POSIX_BYTES_READ", "POSIX_BYTES_WRITTEN")
CONSTRUCTED = {"manifests": "manifest", "sidecars": "sidecar", "shards": "shard", "masks": "masks",
               "tiles": "tiles", "index": "index", "statistics": "statistics"}
FORCING = (("forcing", re.compile(r"/forcing/[a-z_]+/f\d+$")), ("chunk", re.compile(r"/chunks/r\d+/[a-z_]+/c\d+$")))


def records(log):
    for line in subprocess.run([PARSER, log], capture_output=True, text=True).stdout.splitlines():
        p = line.split("\t")
        if len(p) >= 6 and p[0] == "POSIX":
            yield p[5], p[3], float(p[4])


def constructed():
    rows = []
    for ledger in sorted(glob.glob("out/ledgers/profile_*.jsonl")):
        scen = re.match(r"profile_(s\d)_", os.path.basename(ledger)).group(1)
        # Every Default cell of the profiled job at one point counts, pooled.
        runs = [r for r in map(json.loads, open(ledger)) if r["arm"] == "default"]
        points = {}
        for r in runs:
            points.setdefault(r["cell_compute_ratio"] if scen == "s2" else r["scale"], []).append(r)
        for point, cells in points.items():
            job = cells[0]["slurm_job"]
            keys = [r["key"] for r in cells]
            per_file = {}
            logs = sorted(glob.glob(os.path.join(LOGS, job, "*.darshan")))
            for log in logs:
                for path, counter, value in records(log):
                    for key in keys:
                        if "/%s/" % key in path:
                            per_file.setdefault((log, path, key), collections.Counter())[counter] += value
            agg = {}
            for (log, path, key), c in per_file.items():
                cls = CONSTRUCTED.get(path.split("/%s/" % key, 1)[1].split("/")[0])
                if not cls or not (c["POSIX_READS"] + c["POSIX_WRITES"]):
                    continue
                a = agg.setdefault(cls, {"files": set(), "opens": 0, "bytes": 0, "time": 0.0})
                a["files"].add(path)
                a["opens"] += c["POSIX_OPENS"]
                a["bytes"] += c["POSIX_BYTES_READ"] + c["POSIX_BYTES_WRITTEN"]
                a["time"] += sum(c[t] for t in TIME)
            for cls, a in sorted(agg.items()):
                rows.append([scen, point, job, len(logs), cls, len(a["files"]), int(a["opens"]), int(a["bytes"]),
                             round(a["time"], 6), round(a["opens"] / len(a["files"]), 3),
                             round(a["time"] / a["bytes"] * 1e9, 3)])
    with open("out/profiles/constructed.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scenario", "point", "job", "logs", "class", "files", "opens", "bytes", "io_time_s",
                    "opens_per_file", "ns_per_byte"])
        w.writerows(rows)


def forcing():
    rows, votes, jobs = [], collections.defaultdict(list), []
    size = {"forcing": 4 << 20, "chunk": 64 << 10}
    for ledger in sorted(glob.glob("out/ledgers/forcing_profile_[0-9].jsonl")):
        job = json.loads(open(ledger).readline())["slurm_job"]
        jobs.append(job)
        agg = {c: {"files": set(), "opens": 0, "bytes": 0, "time": 0.0} for c in size}
        logs = sorted(glob.glob(os.path.join(LOGS, job, "*.darshan")))
        for log in logs:
            for path, counter, value in records(log):
                cls = next((c for c, rx in FORCING if rx.search(path)), None)
                if cls is None:
                    continue
                a = agg[cls]
                a["files"].add(path)
                if counter == "POSIX_OPENS":
                    a["opens"] += int(value)
                elif counter in BYTES:
                    a["bytes"] += int(value)
                elif counter in TIME:
                    a["time"] += value
        opens = {c: a["opens"] / len(a["files"]) for c, a in agg.items()}
        tpb = {c: a["time"] / a["bytes"] * 1e9 for c, a in agg.items()}
        votes["counts_profile"].append(max(sorted(agg), key=lambda c: (opens[c], -size[c])))
        votes["tpb"].append(max(sorted(agg), key=lambda c: tpb[c]))
        for c, a in sorted(agg.items()):
            rows.append([job, len(logs), c, len(a["files"]), a["opens"], a["bytes"], round(a["time"], 6),
                         round(opens[c], 3), round(tpb[c], 3)])
    picks = {k: max(v, key=lambda c: (v.count(c), -v.index(c))) for k, v in votes.items()}
    with open("out/inputs/forcing_picks.json", "w") as fh:
        json.dump({"64": dict(picks, votes=votes, jobs=jobs)}, fh, indent=1, sort_keys=True)
    with open("out/profiles/forcing.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["job", "logs", "class", "files", "opens", "bytes", "io_time_s", "opens_per_file", "ns_per_byte"])
        w.writerows(rows)


if __name__ == "__main__":
    constructed()
    forcing()
