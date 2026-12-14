import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict

from wait.layout import MIN_STRIPE_BYTES


class Regime(Enum):
    HIDDEN = "hidden"
    BLOCKING = "blocking"
    DEADLINE = "deadline"


@dataclass(frozen=True)
class Constants:
    inline_limit_bytes: int
    saved_ns_per_access: int
    client_cache_bytes: int = 32 * 1024 ** 3
    saved_ns_by_size: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Allocation:
    promoted: Dict[str, int]
    indifferent: bool = False

    def files(self, name):
        return self.promoted.get(name, 0)


@dataclass(frozen=True)
class FileClass:
    name: str
    size_bytes: int
    accesses: int
    ranks_coupled: int
    synchronized: bool
    regime: Regime
    count: int = 1


def saving_for(fc, constants):
    at = {int(k): int(v) for k, v in constants.saved_ns_by_size.items()}
    if not at:
        return constants.saved_ns_per_access
    # the largest measured size at or below this one, else the smallest
    under = [s for s in at if s <= fc.size_bytes]
    return at[max(under)] if under else at[min(at)]


def value_ns(fc, saved_ns_per_access, cold_fraction=1.0):
    if fc.regime is Regime.HIDDEN:
        return 0
    if fc.synchronized:
        # every coupled rank waits for the one cold fetch
        return round(fc.accesses * cold_fraction * fc.ranks_coupled
                     * saved_ns_per_access)
    return round(fc.accesses * cold_fraction * saved_ns_per_access)


def cold_accesses(fc, cache_bytes):
    # re-reads come from the client page cache and save nothing
    working_set = fc.count * fc.size_bytes
    if working_set <= cache_bytes:
        return 1.0
    return fc.accesses * (1.0 - cache_bytes / working_set)


def dom_bytes(size_bytes, dom_extent_bytes):
    return min(size_bytes, dom_extent_bytes)


def extent_for(inline_limit_bytes):
    units = math.ceil(inline_limit_bytes / MIN_STRIPE_BYTES)
    return units * MIN_STRIPE_BYTES


def is_promotable(size_bytes, inline_limit_bytes):
    # the limit, not the extent: a file between them still pays a full read
    return 0 < size_bytes <= inline_limit_bytes


def bytes_for(fc, dom_extent_bytes):
    return fc.count * dom_bytes(fc.size_bytes, dom_extent_bytes)


def density_ns_per_byte(fc, saved_ns_per_access, dom_extent_bytes, cold=1.0):
    return value_ns(fc, saved_ns_per_access, cold) / dom_bytes(fc.size_bytes, dom_extent_bytes)
