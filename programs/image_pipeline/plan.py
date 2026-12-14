import csv
import json
import os
import sys
import tarfile

sys.path.insert(0, os.getcwd())
from wait import arms, menu  # noqa: E402
from wait.model import FileClass, Regime, dom_bytes, extent_for, is_promotable  # noqa: E402

SHARE = 0.45
# The one reading that missed, to time what a wrong reading costs.
READING = "labels/programs/image_mix_claude-sonnet-5_named_3.json"


def kind(name):
    parts = name.split("/")
    if len(parts) >= 4 and parts[-1].endswith(".JPEG"):
        return parts[1]
    return "unread"


def main(master, profile_dir, plan_path, csv_path):
    consts = arms.constants()
    extent = extent_for(consts.inline_limit_bytes)
    with tarfile.open(master) as t:
        files = [(m.name, m.size) for m in t.getmembers() if m.isfile()]
    size = dict(files)
    with open(os.path.join(profile_dir, "darshan_counts.json")) as fh:
        opens = json.load(fh)["opens"]
    with open(os.path.join(profile_dir, "darshan_tpb.json")) as fh:
        tpb = json.load(fh)
    eligible = {n for n, s in files if is_promotable(s, consts.inline_limit_bytes)}
    dcost = {n: dom_bytes(s, extent) for n, s in files if n in eligible}
    budgets = {"mdt": int(SHARE * sum(dcost[n] for n in eligible if kind(n) == "train")),
               "flash": int(SHARE * sum(s for n, s in files if kind(n) == "train"))}

    def file_classes(regime):
        return [FileClass(n, s, accesses=0 if kind(n) == "unread" else 1, ranks_coupled=1,
                          synchronized=False, regime=regime[kind(n)], count=1)
                for n, s in files]

    classes = file_classes({"val": Regime.BLOCKING, "train": Regime.HIDDEN, "unread": Regime.BLOCKING})
    with open(READING) as fh:
        read = {c["name"].split("_")[0]: Regime(c["regime"]) for c in json.load(fh)["classes"]}
    reading_classes = file_classes(dict(read, unread=Regime.BLOCKING))

    def from_alloc(a):
        out = {"dom": [], "flash": []}
        for c in classes:
            for p in ("dom", "flash"):
                if a.files(c.name, p):
                    out[p].append(c.name)
        return out

    def file_tpb(n):
        t, b = tpb["files"].get(n, (0.0, 0))
        return t / b if b else 0.0

    def class_tpb(n):
        c = tpb["classes"].get(n.split("/")[1])
        return c["time_s"] / c["bytes"] if c and c["bytes"] else 0.0

    def fill(order):
        out, left, used = {"dom": [], "flash": []}, dict(budgets), set()
        for n, s in order:
            if n in eligible and dcost[n] <= left["mdt"]:
                out["dom"].append(n)
                left["mdt"] -= dcost[n]
                used.add(n)
        for n, s in order:
            if n not in used and s <= left["flash"]:
                out["flash"].append(n)
                left["flash"] -= s
        return out

    by_counts = sorted(files, key=lambda f: (-opens.get(f[0], 0), f[1], f[0]))
    by_tpb = sorted(files, key=lambda f: (-class_tpb(f[0]), -file_tpb(f[0]), f[1], f[0]))
    costs = menu.load_costs(menu.COSTS, "delayed")
    plans = {
        "default_home": {"dom": [], "flash": [], "rest": "default"},
        "size": dict(from_alloc(menu.size_placement(classes, budgets, consts)), rest="disk"),
        "counts": dict(fill(by_counts), rest="disk"),
        "wait_menu": dict(from_alloc(menu.allocate_menu(classes, budgets, consts, costs)), rest="disk"),
        "tpb": dict(fill(by_tpb), rest="disk"),
        "reading_sonnet": dict(from_alloc(menu.allocate_menu(reading_classes, budgets, consts, costs)), rest="disk"),
    }
    rows = []
    for arm, p in plans.items():
        where = {n: "dom" for n in p["dom"]}
        where.update({n: "flash" for n in p["flash"]})
        row = {"arm": arm, "rest_layout": p["rest"]}
        for k in ("train", "val"):
            for pl in ("dom", "flash", "disk"):
                sel = [n for n, _ in files if kind(n) == k and where.get(n, "disk") == pl]
                row["%s_%s_files" % (k, pl)] = len(sel)
                row["%s_%s_bytes" % (k, pl)] = sum(size[n] for n in sel)
        row["mdt_used_bytes"] = sum(dcost[n] for n in p["dom"])
        row["flash_used_bytes"] = sum(size[n] for n in p["flash"])
        row["mdt_budget_bytes"] = budgets["mdt"]
        row["flash_budget_bytes"] = budgets["flash"]
        rows.append(row)
    with open(plan_path, "w") as fh:
        json.dump({"files": len(files), "budgets": budgets, "plans": plans}, fh)
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:5])
