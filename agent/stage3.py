import json
import os
from concurrent.futures import ThreadPoolExecutor

from agent import classify
from wait import arms

SCENARIOS = {
    "s1": ("wait.experiments.s1_barrier", ("manifest", "sidecar", "shard")),
    "s2": ("wait.experiments.s2_hidden", ("tiles", "masks")),
    "s3": ("wait.experiments.s3_deadline", ("index", "statistics")),
}
PROGRAMS = {
    "s6": ("wait/experiments/s6_forcing.py", ("forcing", "chunk")),
    "image_mix": ("programs/image_pipeline/train_multi.py", ("train_images", "val_images")),
}
# How each job was started, as the reader is told.
LAUNCH = {
    "s1": "32 ranks on two nodes, 16 per node, and WAIT_SCALE=32",
    "s2": "one process, and WAIT_SCALE=1",
    "s3": "32 ranks on two nodes, 16 per node, and WAIT_SCALE=32",
    "s6": "16 ranks on two nodes, 8 per node, and WAIT_SCALE=16 WAIT_S6_HASHES=64",
    "image_mix": "8 ranks on two nodes, 4 per node, and WAIT_SCALE=8 WAIT_IMG_WORKERS=6 "
                 "WAIT_IMG_PREFETCH=8 WAIT_IMG_EVAL_SCALE=1.25",
}
QUESTIONS = ("regime", "couples_all_ranks", "has_deadline", "accesses")
RANKS = 32
MODELS = ("claude-opus-5", "claude-sonnet-5")


def source_path(module):
    return os.path.join(*module.split(".")) + ".py"


def truth(name):
    module_name, _names = SCENARIOS[name]
    os.environ["WAIT_SCALE"] = str(RANKS)
    module = __import__(module_name, fromlist=["file_classes"])
    cell = module.cells[-1]
    out = {}
    for fc in module.file_classes(cell):
        out[fc.name] = {"regime": fc.regime.value,
                        "couples_all_ranks": fc.ranks_coupled > 1,
                        "has_deadline": fc.regime.value == "deadline",
                        "accesses": fc.accesses}
    return out


def ordered(names, run):
    # Every other reading gets the names in reverse, so their order tells nothing.
    return tuple(names) if run % 2 == 0 else tuple(reversed(names))


def _jobs():
    for name, (module, names) in sorted(SCENARIOS.items()):
        for model in MODELS:
            for anonymise in (False, True):
                condition = "anon" if anonymise else "named"
                for run in range(5):
                    yield (source_path(module), ordered(names, run), LAUNCH[name], model, anonymise,
                           "labels/claude_code/%s_%s_%s_%d.json" % (name, model, condition, run))
    variants = json.load(open("agent/variants/expected.json"))
    for sc, byname in sorted(variants.items()):
        for v, var in sorted(byname.items()):
            for model in MODELS:
                for run in range(3):
                    yield ("agent/variants/%s/%s.py" % (sc, v), ordered(var["names"], run), LAUNCH[sc],
                           model, False, "labels/variants/%s_%s_%s_%d.json" % (sc, v, model, run))
    for prog, (path, names) in sorted(PROGRAMS.items()):
        for model in MODELS:
            for run in range(5):
                yield (path, ordered(names, run), LAUNCH[prog], model, False,
                       "labels/programs/%s_%s_named_%d.json" % (prog, model, run))


def _one(job):
    path, names, launch, model, anonymise, out = job
    if os.path.exists(out):
        with open(out) as fh:
            stored = json.load(fh)
        # A stored failure is asked again.
        if not stored.get("error"):
            return stored
    # A failed call is recorded, so it does not stop the others.
    try:
        got = classify.label(path, names, launch, model=model, anonymise=anonymise)
    except Exception as exc:
        got = {"model": model, "classes": [], "error": "%s: %s" % (type(exc).__name__, exc)}
    got["source"] = path
    with open(out, "w") as fh:
        json.dump(got, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return got


def fetch(workers=8):
    for d in ("labels/claude_code", "labels/variants", "labels/programs"):
        os.makedirs(d, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_one, list(_jobs())))


def _promoted(arm, classes, budget_bytes, consts):
    counts = arms.promoted_counts(arm, classes, budget_bytes, consts)
    return sorted(k for k, v in counts.items() if v)


if __name__ == "__main__":
    got = fetch()
    print("%d readings, %d failed" % (len(got), sum(1 for g in got if g.get("error"))))
