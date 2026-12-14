import csv
import dataclasses
import glob
import json
import os
import sys

sys.path.insert(0, os.getcwd())
from agent import stage3  # noqa: E402
from wait import arms, menu  # noqa: E402
from wait.model import FileClass, Regime  # noqa: E402

PROPS = stage3.QUESTIONS


def substitute(classes, said, ranks, rename={}):
    out = []
    for fc in classes:
        got = said[rename.get(fc.name, fc.name)]
        couples = bool(got["couples_all_ranks"])
        out.append(dataclasses.replace(fc, regime=Regime(got["regime"]), ranks_coupled=ranks if couples else 1,
                                       synchronized=couples, accesses=max(1, abs(int(got["accesses"])))))
    return tuple(out)


def workload(sc):
    os.environ["WAIT_SCALE"] = str(stage3.RANKS)
    module = __import__(stage3.SCENARIOS[sc][0], fromlist=["file_classes"])
    cell = module.cells[-1]
    return tuple(module.file_classes(cell)), module.budget_bytes(cell)


def promoted(classes, budget, consts):
    # A tie is broken by the order of the classes, so a placement must hold in both orders.
    return {tuple(stage3._promoted("wait", c, budget, consts)) for c in (classes, classes[::-1])}


def program(prog):
    if prog == "s6":
        os.environ["WAIT_SCALE"] = "16"
        from wait.experiments import s6_forcing as m
        cell = m.Cell("wait_menu")
        return m.file_classes(cell, 16), m.budgets(cell), ("flash",), 16
    classes = (FileClass("train_images", 75302934 // 9469, accesses=1, ranks_coupled=1,
                         synchronized=False, regime=Regime.HIDDEN, count=9469),
               FileClass("val_images", 102562443 // 3925, accesses=5, ranks_coupled=1,
                         synchronized=False, regime=Regime.BLOCKING, count=3925))
    return classes, {"mdt": 33886320, "flash": 33886320, "disk": None}, ("dom", "flash"), 8


# A reading gives the same placement when the allocator, fed its answers, places the files
# as it does from the expected answers.
def main():
    consts = arms.constants()
    counts, placement = {}, []

    def mark(group, reader, said, expected):
        for cls, want in expected.items():
            for q in PROPS:
                c = counts.setdefault((group, reader, q), [0, 0])
                c[0] += 1
                c[1] += said.get(cls, {}).get(q) == want[q]

    for sc in ("s1", "s2", "s3"):
        truth = stage3.truth(sc)
        classes, budget = workload(sc)
        want = promoted(classes, budget, consts)
        for path in sorted(glob.glob("labels/claude_code/%s_*.json" % sc)):
            a = json.load(open(path))
            said = {c["name"]: c for c in a["classes"]}
            mark("workloads", a["model"], said, truth)
            got = promoted(substitute(classes, said, stage3.RANKS), budget, consts)
            placement.append(["workloads", a["model"], os.path.basename(path), got == want])

    variants = json.load(open("agent/variants/expected.json"))
    for sc, byname in sorted(variants.items()):
        classes, budget = workload(sc)
        for vname, var in sorted(byname.items()):
            back = {v: k for k, v in var["original"].items()}
            want = promoted(substitute(classes, var["expected"], stage3.RANKS, back), budget, consts)
            for path in sorted(glob.glob("labels/variants/%s_%s_*.json" % (sc, vname))):
                a = json.load(open(path))
                model = os.path.basename(path)[:-5].split("_")[-2]
                said = {c["name"]: c for c in a["classes"]}
                mark("variants", model, said, var["expected"])
                got = promoted(substitute(classes, said, stage3.RANKS, back), budget, consts)
                placement.append(["variants", model, os.path.basename(path), got == want])

    expected = json.load(open("agent/programs_expected.json"))
    costs = menu.load_costs(condition="delayed")
    for prog in ("s6", "image_mix"):
        exp = {k: v for k, v in expected[prog].items() if k != "source"}
        classes, budgets, places, ranks = program(prog)
        place = lambda cl: {tuple(sorted((c.name, str(menu.allocate_menu(o, budgets, consts, costs,
                                                                        placements=places).full(c)))
                                         for c in o)) for o in (cl, cl[::-1])}
        want = place(classes)
        for path in sorted(glob.glob("labels/programs/%s_*.json" % prog)):
            a = json.load(open(path))
            said = {c["name"]: c for c in a["classes"]}
            mark(prog, a["model"], said, exp)
            placement.append([prog, a["model"], os.path.basename(path), place(substitute(classes, said, ranks)) == want])

    with open("out/results/readings.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "reader", "property", "answers", "right"])
        w.writerows([list(k) + v for k, v in sorted(counts.items())])
    with open("out/results/readings_placement.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "reader", "reading", "same_placement"])
        w.writerows(placement)


if __name__ == "__main__":
    main()
