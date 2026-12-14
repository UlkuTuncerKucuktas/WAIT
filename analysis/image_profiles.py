import csv
import glob
import json
import os


def combine(d):
    counts, files, rows = {}, {}, []
    paths = sorted(glob.glob(os.path.join(d, "profile_*_counts.json")))
    for cpath in paths:
        c, t = json.load(open(cpath)), json.load(open(cpath.replace("_counts.json", "_tpb.json")))
        for f, k in c["opens"].items():
            counts[f] = counts.get(f, 0) + k
        for f, (tm, b) in t["files"].items():
            a = files.setdefault(f, [0.0, 0])
            a[0] += tm
            a[1] += b
        opens = {}
        for k in ("train", "val"):
            fs = [f for f in c["opens"] if f.split("/")[1:2] == [k]]
            opens[k] = sum(c["opens"][f] for f in fs) / len(fs)
        rows.append([os.path.basename(cpath)[:-len("_counts.json")], opens["train"], opens["val"],
                     t["classes"]["train"]["ns_per_byte"], t["classes"]["val"]["ns_per_byte"]])
    classes = {}
    for f, (tm, b) in files.items():
        a = classes.setdefault(f.split("/")[1], {"files": 0, "time_s": 0.0, "bytes": 0})
        a["files"] += 1
        a["time_s"] += tm
        a["bytes"] += b
    for a in classes.values():
        a["ns_per_byte"] = round(a["time_s"] / a["bytes"] * 1e9, 3)
    json.dump({"opens": counts, "profiles": len(paths)}, open(os.path.join(d, "darshan_counts.json"), "w"))
    json.dump({"profiles": len(paths), "classes": classes, "files": dict(sorted(files.items()))},
              open(os.path.join(d, "darshan_tpb.json"), "w"))
    with open(os.path.join(d, "profile_picks.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["profile", "train_opens_per_file", "val_opens_per_file", "train_ns_per_byte", "val_ns_per_byte"])
        w.writerows(rows)


if __name__ == "__main__":
    for model in ("tiny", "mobilenet"):
        combine("out/profiles/image/" + model)
