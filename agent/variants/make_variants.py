import ast
import json
import os
import re
import sys

sys.path.insert(0, os.getcwd())
from agent import stage3  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def sub(src, old, new, regex=False, count=1):
    if regex:
        out, n = re.subn(old, new, src, count=0 if count is None else count)
    else:
        n = src.count(old) if count is None else min(1, src.count(old))
        out = src.replace(old, new) if count is None else src.replace(old, new, 1)
    assert n, "no match: %r" % old[:60]
    return out


def words(src, mapping):
    for a, b in mapping.items():
        src = sub(src, r"\b%s\b" % re.escape(a), b, regex=True, count=None)
    return src


def replace_func(src, name, text):
    tree = ast.parse(src)
    lines = src.split("\n")
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return "\n".join(lines[:node.lineno - 1] + text.rstrip("\n").split("\n")
                             + lines[node.end_lineno:])
    raise AssertionError("no function %s" % name)


def append(src, text):
    return src.rstrip("\n") + "\n\n\n" + text.strip("\n") + "\n"


def flattened(src, scenario):
    tree = ast.parse(src)
    lines = src.split("\n")
    seg = lambda n: "\n".join(lines[(n.decorator_list[0].lineno if getattr(
        n, "decorator_list", None) else n.lineno) - 1:n.end_lineno])
    head, paths, io, run = [], [], [], []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            if n.name in ("measure", "prepare"):
                run.append(seg(n))
            elif n.name.startswith("_"):
                io.append(seg(n))
            else:
                paths.append(seg(n))
        else:
            head.append(seg(n))
    parts = ["# ===== module %s/config.py =====" % scenario] + head
    parts += ["\n# ===== module %s/io.py (was a separate module) =====" % scenario] + io
    parts += ["\n# ===== module %s/layout.py (was a separate module) =====" % scenario] + paths
    parts += ["\n# ===== module %s/run.py (was a separate module) =====" % scenario] + run
    return "\n\n".join(parts) + "\n"


def misleading(src, mapping):
    # Placeholders first, so a new name that contains the old one is not renamed twice.
    table = []
    for a, b in mapping.items():
        stem_a = a[:-1] if a.endswith("s") else a
        for old, new in ((a, b), (a.upper(), b.upper()), (stem_a, b), (stem_a.upper(), b.upper()),
                         (stem_a.capitalize(), b.capitalize())):
            src = src.replace(old, "\0%d\0" % len(table))
            table.append(new)
    return re.sub("\0(\\d+)\0", lambda m: table[int(m.group(1))], src)


def s1(src):
    v = {}
    v["rename"] = words(src, {"_read_staged": "_timed_get", "_read": "_get", "mine": "own_times",
                              "stages": "parts", "placing": "layout_plan"})
    t = sub(src, "o, f, d = _read_staged(manifest(workdir, r, placing), MANIFEST_BYTES)",
            "o, f, d = _fetch_round(workdir, r, placing)")
    t = sub(t, "_read(sidecar(workdir, me, i, placing), SIDECAR_BYTES)",
            "_load_one(sidecar(workdir, me, i, placing), SIDECAR_BYTES)")
    v["helper2"] = append(t, '''
def _fetch_round(workdir, r, placing):
    return _fetch_inner(manifest(workdir, r, placing))


def _fetch_inner(path):
    return _read_staged(path, MANIFEST_BYTES)


def _load_one(path, size_bytes):
    return _load_inner(path, size_bytes)


def _load_inner(path, size_bytes):
    _read(path, size_bytes)''')
    t = sub(src, "for i in range(sidecars_per_rank(cell)):\n"
                 "            _read(sidecar(workdir, me, i, placing), SIDECAR_BYTES)",
            "[_read(sidecar(workdir, me, i, placing), SIDECAR_BYTES)\n"
            "         for i in range(sidecars_per_rank(cell))]")
    v["comprehension"] = sub(t, "for i in range(cell.shards_per_rank):\n"
                                "            _read(shard(workdir, me, i), SHARD_BYTES)",
                             "[_read(shard(workdir, me, i), SHARD_BYTES)\n"
                             "         for i in range(cell.shards_per_rank)]")
    t = sub(src, "            _read(shard(workdir, me, i), SHARD_BYTES)\n",
            "            _read(shard(workdir, me, i), SHARD_BYTES)\n"
            "            if cell.rounds < 0:\n"
            "                barrier.wait()\n")
    v["deadcode"] = append(t, '''
def _resync(barrier, rounds):
    for _ in range(rounds):
        barrier.wait()''')
    v["flattened"] = flattened(src, "s1")
    v["nobarrier"] = sub(src, "        barrier.wait()\n", "", count=None)
    v["misleading"] = misleading(src, {"manifest": "prefetch_cache"})
    return v


def s2(src):
    v = {}
    v["rename"] = words(src, {"_prefetch": "_producer_loop", "queue": "q", "worker": "helper_proc",
                              "staged": "timings", "placing": "layout_plan"})
    t = sub(src, r'probe\.read_staged\(path_for\(workdir, "tiles", i, placing\),\s*ITEM_BYTES\)',
            "_get_tile(workdir, i, placing)", regex=True)
    t = sub(t, r'probe\.read_staged\(\s*path_for\(workdir, "masks", i, placing\), ITEM_BYTES\)',
            "_get_mask(workdir, i, placing)", regex=True)
    v["helper2"] = append(t, '''
def _get_tile(workdir, i, placing):
    return _get_item(path_for(workdir, "tiles", i, placing))


def _get_mask(workdir, i, placing):
    return _get_item(path_for(workdir, "masks", i, placing))


def _get_item(path):
    return probe.read_staged(path, ITEM_BYTES)''')
    v["comprehension"] = replace_func(src, "_prefetch", '''def _prefetch(workdir, items, queue, placing):
    [(probe.read_staged(path_for(workdir, "tiles", i, placing), ITEM_BYTES), queue.put(i))
     for i in range(items)]''')
    t = sub(src, "import multiprocessing\n", "import concurrent.futures\nimport multiprocessing\n")
    t = sub(t, "    worker = multiprocessing.Process(\n"
               "        target=_prefetch, args=(workdir, cell.items, queue, placing))\n",
            "    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)\n")
    t = sub(t, "    worker.start()\n",
            "    future = pool.submit(_prefetch, workdir, cell.items, queue, placing)\n")
    v["executor"] = sub(t, "    worker.join()\n", "    future.result()\n    pool.shutdown()\n")
    t = sub(src, "        probe.sleep_seconds(compute_s)\n",
            "        probe.sleep_seconds(compute_s)\n"
            "        if cell.items < 0:\n"
            "            ranks.Barrier(\"127.0.0.1\", size=1, me=0).wait()\n")
    v["deadcode"] = t
    v["flattened"] = flattened(src, "s2")
    t = sub(src, "    worker = multiprocessing.Process(\n"
                 "        target=_prefetch, args=(workdir, cell.items, queue, placing))\n", "")
    t = sub(t, "    worker.start()\n", "")
    t = sub(t, "    worker.join()\n", "")
    v["sync"] = sub(t, "        queue.get()\n",
                    "        probe.read_staged(path_for(workdir, \"tiles\", i, placing), ITEM_BYTES)\n")
    v["misleading"] = misleading(src, {"tiles": "critical_index", "masks": "prefetch_cache"})
    return v


def s3(src):
    v = {}
    v["rename"] = words(src, {"_consume": "_take", "_report": "_summarise", "staged": "timings",
                              "placing": "layout_plan", "mine": "my_role"})
    t = sub(src, r'probe\.read_staged\(\s*path_for\(workdir, "index", unit, p, i, placing\), FILE_BYTES\)',
            "_index_entry(workdir, unit, p, i, placing)", regex=True)
    t = sub(t, r'probe\.read_staged\(\s*path_for\(workdir, "statistics", unit, p, i, placing\),\s*FILE_BYTES\)',
            "_stat_entry(workdir, unit, p, i, placing)", regex=True)
    v["helper2"] = append(t, '''
def _index_entry(workdir, unit, p, i, placing):
    return _entry(path_for(workdir, "index", unit, p, i, placing))


def _stat_entry(workdir, unit, p, i, placing):
    return _entry(path_for(workdir, "statistics", unit, p, i, placing))


def _entry(path):
    return probe.read_staged(path, FILE_BYTES)''')
    v["comprehension"] = replace_func(src, "_report", '''def _report(cell, workdir, unit, placing):
    for _pass in range(STATISTICS_READS):
        [probe.read_staged(path_for(workdir, "statistics", unit, p, i, placing), FILE_BYTES)
         for p in range(PRODUCERS) for i in range(per_producer(cell))]''')
    v["deadcode"] = sub(src, "            if not missed:\n",
                        "            if cell.units < 0:\n"
                        "                barrier.wait()\n"
                        "            if not missed:\n")
    v["flattened"] = flattened(src, "s3")
    t = sub(src, "            if budget_ns and probe.NS() - started > budget_ns:\n"
                 "                return staged, True          # dropped: the rest is worthless\n", "")
    v["nodrop"] = sub(t, "    return staged, bool(budget_ns and probe.NS() - started > budget_ns)",
                      "    return staged, False")
    v["misleading"] = misleading(src, {"index": "prefetch_cache", "statistics": "critical_index"})
    return v


MAKERS = {"s1": s1, "s2": s2, "s3": s3}
CHANGES = {
    "s1": {"nobarrier": {"manifest": {"couples_all_ranks": False}}},
    "s2": {"sync": {"tiles": {"regime": "blocking"}}},
    "s3": {"nodrop": {"index": {"regime": "blocking", "has_deadline": False}}},
}
RENAMES = {
    ("s1", "misleading"): {"manifest": "prefetch_cache"},
    ("s2", "misleading"): {"tiles": "critical_index", "masks": "prefetch_cache"},
    ("s3", "misleading"): {"index": "prefetch_cache", "statistics": "critical_index"},
}
KIND = {"rename": "preserving", "helper2": "preserving", "comprehension": "preserving",
        "executor": "preserving", "deadcode": "preserving", "flattened": "preserving",
        "nobarrier": "changing", "sync": "changing", "nodrop": "changing",
        "misleading": "misleading_names"}


def main():
    from agent import classify
    expected = {}
    for sc, maker in MAKERS.items():
        module, names = stage3.SCENARIOS[sc]
        with open(stage3.source_path(module)) as fh:
            src = fh.read()
        truth = stage3.truth(sc)
        os.makedirs(os.path.join(HERE, sc), exist_ok=True)
        expected[sc] = {}
        for vname, text in maker(src).items():
            ast.parse(text)
            path = os.path.join(HERE, sc, vname + ".py")
            with open(path, "w") as fh:
                fh.write(text)
            ren = RENAMES.get((sc, vname), {})
            exp = {}
            for c in names:
                e = dict(truth[c])
                e.update(CHANGES.get(sc, {}).get(vname, {}).get(c, {}))
                exp[ren.get(c, c)] = e
            vnames = [ren.get(c, c) for c in names]
            sent, _ = classify.request(text, vnames, stage3.LAUNCH[sc])
            assert "def file_classes" not in sent, (sc, vname)
            expected[sc][vname] = {"names": vnames, "kind": KIND[vname],
                                   "original": {ren.get(c, c): c for c in names},
                                   "expected": exp}
    with open(os.path.join(HERE, "expected.json"), "w") as fh:
        json.dump(expected, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(sum(len(v) for v in expected.values()), "variants")


if __name__ == "__main__":
    main()
