import json
import os
import subprocess
import sys
import tarfile
import time

sys.path.insert(0, os.getcwd())
from wait import advisor, arms, lustre, menu  # noqa: E402
from wait.layout import MIB  # noqa: E402


def setstripe_many(dirs, layout):
    spec = layout.spec().split()
    for i in range(0, len(dirs), 200):
        subprocess.run(["lfs", "setstripe"] + spec + dirs[i:i + 200], check=True)


def count(cmd):
    out = subprocess.run(cmd + " | wc -l", shell=True, capture_output=True, text=True).stdout
    return int(out.strip() or 0)


def main(master, plan_path, arm, dest):
    t0 = time.time()
    consts = arms.constants()
    with open(plan_path) as fh:
        plan = json.load(fh)["plans"][arm]
    dom, flash = set(plan["dom"]), set(plan["flash"])
    os.makedirs(dest)
    with tarfile.open(master) as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        dirs = sorted({os.path.join(dest, os.path.dirname(m.name)) for m in members} | {dest})
        for d in dirs:
            os.makedirs(d, exist_ok=True)
        passes = [("dom", [m for m in members if m.name in dom],
                   advisor.promoted_layout(consts, 1, MIB)),
                  ("flash", [m for m in members if m.name in flash],
                   menu.layout_of("flash", consts)),
                  ("rest", [m for m in members if m.name not in dom and m.name not in flash],
                   menu.layout_of("disk", consts) if plan["rest"] == "disk" else None)]
        n = {}
        # Files take the layout of their directory, so the directories are set again before each pass.
        for name, sel, layout in passes:
            n[name] = len(sel)
            if not sel:
                continue
            if layout is not None:
                setstripe_many(dirs, layout)
            for m in sel:
                tar.extract(m, dest)
    lustre.flush(dest)
    q = "'%s'" % dest
    print(json.dumps({"files": len(members), "placed_dom": n["dom"], "placed_flash": n["flash"],
                      "placed_rest": n["rest"], "rest_layout": plan["rest"],
                      "on_mdt": count("lfs find %s -type f -L mdt" % q),
                      "on_flash": count("lfs find %s -type f --pool flash" % q),
                      "stage_s": round(time.time() - t0, 1), "staged_end": round(time.time(), 1)}))


if __name__ == "__main__":
    main(*sys.argv[1:5])
