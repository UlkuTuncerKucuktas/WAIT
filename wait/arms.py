import os
import json

from wait import advisor, policies
from wait.layout import MIB
from wait.model import (Allocation, Constants, cold_accesses, dom_bytes, extent_for,
                        is_promotable, saving_for, value_ns)

CONSTANTS = "constants.json"


def constants():
    with open(CONSTANTS) as fh:
        return Constants(**json.load(fh))


def _other_outcome(classes, chosen, budget_bytes, extent, limit):
    eligible = [c for c in classes
                if is_promotable(c.size_bytes, limit) and chosen.files(c.name) == 0]
    promoted, left = {}, budget_bytes
    for c in eligible:
        per_file = dom_bytes(c.size_bytes, extent)
        taken = min(c.count, left // per_file)
        if taken:
            promoted[c.name] = taken
            left -= taken * per_file
    return Allocation(promoted, indifferent=True)


GRID_PREFIX = "grid:"
GRID_FRACTIONS = (0, 25, 50, 75, 100)


def grid_arm(fractions):
    return GRID_PREFIX + ",".join("%s=%d" % (k, v) for k, v in sorted(fractions.items()))


def grid_arms(waited, decoy):
    return [grid_arm({waited: w, decoy: d}) for w in GRID_FRACTIONS for d in GRID_FRACTIONS]


def parse_grid_arm(arm):
    out = {}
    for part in arm[len(GRID_PREFIX):].split(","):
        if part:
            name, pct = part.split("=")
            out[name] = int(pct)
    return out


def grid_allocation(arm, classes):
    pct = parse_grid_arm(arm)
    return Allocation({c.name: (c.count * pct[c.name] + 50) // 100
                       for c in classes if pct.get(c.name)})


def allocation(arm, classes, budget_bytes, consts):
    extent = extent_for(consts.inline_limit_bytes)
    if arm == "default":
        return policies.nothing(classes, budget_bytes, extent)
    if arm.startswith(GRID_PREFIX):
        return grid_allocation(arm, classes)
    if arm == "size":
        return policies.size_threshold(classes, budget_bytes, extent,
                                       consts.inline_limit_bytes)
    chosen = advisor.allocate(classes, budget_bytes, consts)
    if arm == "wait":
        return chosen
    picked = policies.access_count(classes, budget_bytes, extent)
    if picked.indifferent:
        # an indifferent rule flips a coin: WAIT's arm is one outcome, this is the other
        return _other_outcome(classes, chosen, budget_bytes, extent,
                              consts.inline_limit_bytes)
    return picked


def predicted_value_ns(arm, classes, budget_bytes, consts):
    allocated = allocation(arm, classes, budget_bytes, consts)
    total = 0
    for c in classes:
        promoted = allocated.files(c.name)
        if not promoted:
            continue
        cold = cold_accesses(c, consts.client_cache_bytes) / max(1, c.accesses)
        total += promoted * value_ns(c, saving_for(c, consts), cold)
    return total


def promoted_counts(arm, classes, budget_bytes, consts):
    allocated = allocation(arm, classes, budget_bytes, consts)
    return {c.name: min(allocated.files(c.name), c.count) for c in classes}


def is_promoted(index, promoted, count):
    # spread evenly over the indices, which are time, not taken from the front
    if promoted <= 0:
        return False
    if promoted >= count:
        return True
    return (index * promoted) // count != ((index + 1) * promoted) // count


def tier_dir(base, index, promoted, count):
    # one directory per layout: a layout set per file makes open 2.7x slower
    if promoted <= 0 or promoted >= count:
        return base
    return os.path.join(base, "dom" if is_promoted(index, promoted, count)
                        else "ost")


def tier_dirs(base, promoted, count):
    if promoted <= 0 or promoted >= count:
        return [(base, promoted >= count)]
    return [(os.path.join(base, "dom"), True),
            (os.path.join(base, "ost"), False)]


def layout_for(promoted, consts):
    if promoted:
        return advisor.promoted_layout(consts, 1, MIB)
    return advisor.default_layout(1, MIB)


def baseline_decisions(classes, budget_bytes, consts):
    extent = extent_for(consts.inline_limit_bytes)
    picked = {
        "size_threshold": policies.size_threshold(
            classes, budget_bytes, extent, consts.inline_limit_bytes),
        "access_count": policies.access_count(classes, budget_bytes, extent),
    }
    return {name: {"promoted": sorted(k for k, v in a.promoted.items() if v),
                   "indifferent": a.indifferent}
            for name, a in picked.items()}
