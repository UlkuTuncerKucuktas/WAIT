import json
from dataclasses import dataclass
from typing import Dict

from wait.layout import MIB, dom, plain
from wait.model import (Regime, cold_accesses, dom_bytes, extent_for,
                        is_promotable, value_ns)

COSTS = "out/inputs/layout_costs.json"
PLACEMENTS = ("dom", "flash", "disk")


@dataclass(frozen=True)
class Costs:
    total_ns: Dict[str, Dict[int, int]]
    dom_saving_ns: Dict[int, int]
    inline_limit_bytes: int


def load_costs(path=COSTS, condition="delayed"):
    with open(path) as fh:
        data = json.load(fh)
    table = data["conditions"][condition]["total_ns"]
    return Costs({p: {int(s): int(v) for s, v in t.items()} for p, t in table.items()},
                 {int(s): int(v) for s, v in data["a2_dom_saving_ns_by_size"].items()},
                 int(data["inline_limit_bytes"]))


def _at(table, size_bytes):
    # the smallest measured size at or above this one, else the largest scaled by size
    sizes = sorted(table)
    for s in sizes:
        if s >= size_bytes:
            return float(table[s])
    top = sizes[-1]
    return table[top] * size_bytes / float(top)


def pool_of(placement):
    if placement == "dom":
        return "mdt"
    return placement.split("_")[0]


def cost_ns(costs, placement, size_bytes):
    if placement == "dom":
        if not is_promotable(size_bytes, costs.inline_limit_bytes):
            return None
        return _at(costs.total_ns["flash"], size_bytes) - _at(costs.dom_saving_ns, size_bytes)
    return _at(costs.total_ns[placement], size_bytes)


def budget_bytes_per_file(fc, placement, consts):
    if placement == "dom":
        return dom_bytes(fc.size_bytes, extent_for(consts.inline_limit_bytes))
    return fc.size_bytes


def file_value_ns(fc, placement, costs, consts, baseline="disk"):
    saved = cost_ns(costs, baseline, fc.size_bytes) - cost_ns(costs, placement, fc.size_bytes)
    cold = cold_accesses(fc, consts.client_cache_bytes) / max(1, fc.accesses)
    return value_ns(fc, saved, cold)


@dataclass(frozen=True)
class MenuAllocation:
    placed: Dict[str, Dict[str, int]]
    baseline: str = "disk"

    def files(self, name, placement):
        return self.placed.get(name, {}).get(placement, 0)

    def full(self, fc):
        out = {p: n for p, n in self.placed.get(fc.name, {}).items() if n}
        rest = fc.count - sum(out.values())
        if rest > 0:
            out[self.baseline] = out.get(self.baseline, 0) + rest
        return out


def _limited(pool, budgets):
    return budgets.get(pool) is not None


def allocate_menu(classes, budgets, consts, costs, baseline="disk",
                  placements=PLACEMENTS):
    # greedy by gain per budget byte, so with two budgets it can miss the best assignment
    left = {k: v for k, v in budgets.items() if v is not None}
    placed = {c.name: {} for c in classes}
    unplaced = {c.name: c.count for c in classes}

    def options(c):
        out = []
        for p in placements:
            if p == baseline or cost_ns(costs, p, c.size_bytes) is None:
                continue
            v = file_value_ns(c, p, costs, consts, baseline)
            if v > 0:
                out.append((p, v))
        return out

    def fallback(c):
        free = [(v, p) for p, v in options(c) if not _limited(pool_of(p), budgets)]
        return max(free) if free else (0, None)

    def take(c, p, want):
        per_file = budget_bytes_per_file(c, p, consts)
        pool = pool_of(p)
        n = want
        if pool in left:
            n = min(want, left[pool] // per_file)
            left[pool] -= n * per_file
        if n:
            placed[c.name][p] = placed[c.name].get(p, 0) + n
            unplaced[c.name] -= n

    deadline = sorted((c for c in classes if c.regime is Regime.DEADLINE),
                      key=lambda c: c.size_bytes)
    for c in deadline:
        for p, _v in sorted(options(c), key=lambda pv: -pv[1]):
            if unplaced[c.name]:
                take(c, p, unplaced[c.name])

    ranked = []
    for c in classes:
        if c.regime is not Regime.BLOCKING:
            continue
        base_v, _ = fallback(c)
        for p, v in options(c):
            if not _limited(pool_of(p), budgets):
                continue
            gain = v - base_v
            per_file = budget_bytes_per_file(c, p, consts)
            if gain > 0:
                ranked.append((gain / per_file, gain, c, p))
    ranked.sort(key=lambda t: (-t[0], -t[1], t[2].name, t[3]))
    for _d, _g, c, p in ranked:
        if unplaced[c.name]:
            take(c, p, unplaced[c.name])

    for c in classes:
        if c.regime is Regime.HIDDEN or not unplaced[c.name]:
            continue
        _v, p = fallback(c)
        if p is not None:
            take(c, p, unplaced[c.name])
    return MenuAllocation({k: v for k, v in placed.items() if v}, baseline)


def size_placement(classes, budgets, consts, baseline="disk", tiers=("dom", "flash")):
    left = {k: v for k, v in budgets.items() if v is not None}
    placed = {c.name: {} for c in classes}
    unplaced = {c.name: c.count for c in classes}
    for tier in tiers:
        pool = pool_of(tier)
        group = {}
        for c in classes:
            if tier == "dom" and not is_promotable(c.size_bytes, consts.inline_limit_bytes):
                continue
            group.setdefault(c.size_bytes, []).append(c)
        for size in sorted(group):
            members = [c for c in group[size] if unplaced[c.name]]
            per = {c.name: budget_bytes_per_file(c, tier, consts) for c in members}
            want = sum(unplaced[c.name] * per[c.name] for c in members)
            if not members or want <= 0:
                continue
            room = left.get(pool, want)
            share = min(1.0, room / float(want))
            for c in members:
                n = int(unplaced[c.name] * share)
                if pool in left:
                    n = min(n, left[pool] // per[c.name])
                    left[pool] -= n * per[c.name]
                if n:
                    placed[c.name][tier] = n
                    unplaced[c.name] -= n
    return MenuAllocation({k: v for k, v in placed.items() if v}, baseline)


def layout_of(placement, consts):
    if placement == "dom":
        return dom(extent_for(consts.inline_limit_bytes), 1, MIB, "flash")
    return plain(1, MIB, placement)
