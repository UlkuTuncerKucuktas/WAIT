import hashlib
import importlib
import json
import os
import random
import shutil
import socket
import subprocess

from wait import ledger, lustre, ranks
from wait.probe import now_ns

PROVENANCE = "provenance.json"


class PhaseError(RuntimeError):
    pass


def git_rev():
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no",
                            "--", "wait", "agent", "scripts", "constants.json"],
                           capture_output=True, text=True).stdout.strip()
    return rev + "+dirty" if dirty else rev


def env_hash(params):
    text = json.dumps(params, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def workdir(base, experiment, key):
    path = os.path.join(base, experiment, key)
    os.makedirs(path, exist_ok=True)
    return path


def _provenance_path(work):
    return os.path.join(work, PROVENANCE)


def write_provenance(work, extra=None):
    record = {"host": socket.gethostname(), "git_rev": git_rev(),
              "written_ns": now_ns()}
    record.update(extra or {})
    with open(_provenance_path(work), "w") as fh:
        json.dump(record, fh)
    return record


def read_provenance(work):
    with open(_provenance_path(work)) as fh:
        return json.load(fh)


def check_reader_is_not_the_writer(work, same_node_allowed):
    prepared = read_provenance(work)
    here = socket.gethostname()
    # a read on the writer's own node comes from its cache and shows no tier difference
    if prepared["host"] == here and not same_node_allowed:
        raise PhaseError("reader and writer are both %s" % here)
    return prepared["host"], here


def order(name, cells, repeat):
    # shuffled per repeat, cells that differ only in arm together, same order on every rank
    rng = random.Random("%s/%d" % (name, repeat))
    blocks = {}
    for cell in cells:
        fields = ledger.cell_fields(cell)
        block = tuple(sorted((k, str(v)) for k, v in fields.items()
                             if k not in ("arm", "tier")))
        blocks.setdefault(block, []).append(cell)
    grouped = list(blocks.values())
    for block in grouped:
        rng.shuffle(block)
    rng.shuffle(grouped)
    return [cell for block in grouped for cell in block]


def run(module_name, phase, base, ledger_path):
    experiment = importlib.import_module(module_name)
    name = module_name.rsplit(".", 1)[-1]
    finished = ledger.done(ledger_path)
    params = lustre.client_params()
    stamp = env_hash(params)

    # a job that runs one part of the repeats numbers them from WAIT_REPEAT0
    repeats = int(os.environ.get("WAIT_REPEATS") or experiment.repeats)
    first = int(os.environ.get("WAIT_REPEAT0") or 0)
    for repeat in range(first, first + repeats):
        for position, cell in enumerate(order(name, experiment.cells, repeat)):
            scale = ranks.world() if ranks.world() > 1 else None
            key = ledger.key(name, cell, repeat, getattr(cell, "arm", None), scale)
            if phase == "measure" and key in finished:
                continue
            work = workdir(base, name, key)
            if phase == "prepare":
                experiment.prepare(cell, work)
                lustre.flush(work)
                write_provenance(work, {"repeat": repeat, "env_hash": stamp})
                continue
            _measure_one(experiment, name, cell, repeat, key, work,
                         stamp, ledger_path, scale, position)


def _measure_one(experiment, name, cell, repeat, key, work, stamp, ledger_path,
                 scale=None, position=None):
    same_node = bool(getattr(cell, "same_node", False))
    writer, reader = check_reader_is_not_the_writer(work, same_node)

    row = {"key": key, "experiment": name, "repeat": repeat, "scale": scale,
           "arm": getattr(cell, "arm", None), "position": position,
           "prepare_host": writer, "measure_host": reader, "git_rev": git_rev(),
           "slurm_job": os.environ.get("SLURM_JOB_ID"),
           "slurm_nodes": os.environ.get("SLURM_JOB_NODELIST"),
           "env_hash": stamp, "measured_ns": now_ns()}
    row.update({"cell_%s" % k: v for k, v in ledger.cell_fields(cell).items()})

    before = lustre.counters()
    try:
        row.update(experiment.measure(cell, work))
    except Exception as exc:
        # a failed cell is a row with an error, so it is told apart from one that never ran
        row["error"] = "%s: %s" % (type(exc).__name__, exc)
    after = lustre.counters()
    delta = after - before
    row.update({"ost_bulk_rpcs": delta.ost_bulk_rpcs,
                "mdc_intent_locks": delta.mdc_intent_locks,
                "osc_cached_mb_before": before.osc_cached_mb,
                "osc_cached_mb_after": after.osc_cached_mb})
    if ranks.rank() == 0:
        ledger.append(ledger_path, row)
        if "error" not in row:
            shutil.rmtree(work, ignore_errors=True)


def reap(base, ledger_path):
    keys = {r["key"] for r in ledger.rows(ledger_path)}
    removed = 0
    for experiment in os.listdir(base) if os.path.isdir(base) else []:
        root = os.path.join(base, experiment)
        for key in os.listdir(root):
            if key not in keys:
                shutil.rmtree(os.path.join(root, key), ignore_errors=True)
                removed += 1
    return removed
