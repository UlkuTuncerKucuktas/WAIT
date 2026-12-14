from wait.model import Allocation, bytes_for, dom_bytes


def nothing(classes, budget_bytes, dom_extent_bytes):
    return Allocation({})


def size_threshold(classes, budget_bytes, dom_extent_bytes, threshold_bytes):
    eligible = [c for c in classes if c.size_bytes <= threshold_bytes]
    # a threshold cannot rank files of one size, so it fills them proportionally
    sizes = {c.size_bytes for c in eligible}
    return Allocation(_fill_proportional(eligible, budget_bytes, dom_extent_bytes),
                      indifferent=len(sizes) <= 1 and len(eligible) > 1)


def access_count(classes, budget_bytes, dom_extent_bytes):
    # the extent, not the inline limit: a count ranking knows only dom_stripesize
    eligible = [c for c in classes if c.size_bytes <= dom_extent_bytes]
    ranked = sorted(eligible, key=lambda c: (-c.accesses, c.size_bytes, c.name))
    keys = {(c.accesses, c.size_bytes) for c in eligible}
    return Allocation(_fill(ranked, budget_bytes, dom_extent_bytes),
                      indifferent=len(keys) <= 1 and len(eligible) > 1)


def _fill(ordered, budget_bytes, dom_extent_bytes):
    promoted, left = {}, budget_bytes
    for c in ordered:
        per_file = dom_bytes(c.size_bytes, dom_extent_bytes)
        taken = min(c.count, left // per_file)
        if taken:
            promoted[c.name] = taken
            left -= taken * per_file
    return promoted


def _fill_proportional(classes, budget_bytes, dom_extent_bytes):
    wanted = sum(bytes_for(c, dom_extent_bytes) for c in classes)
    if wanted <= 0:
        return {}
    share = min(1.0, budget_bytes / wanted)
    promoted = {}
    for c in classes:
        taken = int(c.count * share)
        if taken:
            promoted[c.name] = taken
    return promoted
