from wait.layout import dom, plain
from wait.model import (Allocation, Regime, cold_accesses, density_ns_per_byte,
                        dom_bytes, extent_for, is_promotable, saving_for)


def _density(fc, constants, extent):
    cold = cold_accesses(fc, constants.client_cache_bytes) / max(1, fc.accesses)
    return density_ns_per_byte(fc, saving_for(fc, constants), extent, cold)


def allocate(classes, budget_bytes, constants):
    extent = extent_for(constants.inline_limit_bytes)
    eligible = [c for c in classes
                if is_promotable(c.size_bytes, constants.inline_limit_bytes)]

    deadline = [c for c in eligible if c.regime is Regime.DEADLINE]
    blocking = [c for c in eligible if c.regime is Regime.BLOCKING
                and _density(c, constants, extent) > 0]
    deadline.sort(key=lambda c: dom_bytes(c.size_bytes, extent))
    blocking.sort(key=lambda c: _density(c, constants, extent), reverse=True)

    promoted, left = {}, budget_bytes
    for c in deadline + blocking:
        per_file = dom_bytes(c.size_bytes, extent)
        taken = min(c.count, left // per_file)
        if taken:
            promoted[c.name] = taken
            left -= taken * per_file
    return Allocation(promoted)


def promoted_layout(constants, stripe_count, stripe_bytes, pool=None):
    return dom(extent_for(constants.inline_limit_bytes), stripe_count, stripe_bytes, pool)


def default_layout(stripe_count, stripe_bytes, pool=None):
    return plain(stripe_count, stripe_bytes, pool)
