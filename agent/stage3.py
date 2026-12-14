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
QUESTIONS = ("regime", "couples_all_ranks", "has_deadline", "accesses")
RANKS = 32
MODELS = ("claude-opus-5", "claude-sonnet-5")
RUNS = 5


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


def label_path(directory, name, model, condition, run):
    return os.path.join(directory, "%s_%s_%s_%d.json"
                        % (name, model.replace(".", ""), condition, run))


def _jobs(directory):
    for name in sorted(SCENARIOS):
        for model in MODELS:
            for anonymise in (False, True):
                condition = "anon" if anonymise else "named"
                for i in range(RUNS):
                    yield (name, model, anonymise, i,
                           label_path(directory, name, model, condition, i))


def _one(job):
    name, model, anonymise, i, path = job
    if os.path.exists(path):
        with open(path) as fh:
            stored = json.load(fh)
        # A stored failure is asked again.
        if not stored.get("error"):
            return stored
    module_name, names = SCENARIOS[name]
    # A failed call is recorded, so it does not stop the others.
    try:
        got = classify.label(source_path(module_name), names, model=model,
                             anonymise=anonymise)
    except Exception as exc:
        got = {"model": model, "classes": [],
               "error": "%s: %s" % (type(exc).__name__, exc)}
    got.update({"scenario": name, "condition": "anon" if anonymise else "named",
                "run": i})
    with open(path, "w") as fh:
        json.dump(got, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return got


def fetch(directory="labels/claude_code", workers=10):
    os.makedirs(directory, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_one, list(_jobs(directory))))


def _promoted(arm, classes, budget_bytes, consts):
    counts = arms.promoted_counts(arm, classes, budget_bytes, consts)
    return sorted(k for k, v in counts.items() if v)


if __name__ == "__main__":
    fetch()
