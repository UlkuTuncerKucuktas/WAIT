from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

KIB = 1024
MIB = 1024 * KIB
MIN_STRIPE_BYTES = 64 * KIB


class Tier(Enum):
    MDT = "mdt"
    OST = "ost"


@dataclass(frozen=True)
class Component:
    end_bytes: Optional[int]
    tier: Tier
    stripe_count: Optional[int] = None
    stripe_bytes: Optional[int] = None
    pool: Optional[str] = None


@dataclass(frozen=True)
class Layout:
    components: Tuple[Component, ...]

    def has_dom(self):
        return self.components[0].tier is Tier.MDT

    def spec(self):
        if len(self.components) == 1 and not self.has_dom():
            return _flags(self.components[0])
        parts = []
        for c in self.components:
            end = "-1" if c.end_bytes is None else format_size(c.end_bytes)
            parts.append("-E " + end)
            parts.append("-L mdt" if c.tier is Tier.MDT else _flags(c))
        return " ".join(parts)


def _flags(c):
    # without -S a component after a DoM one takes the DoM extent as its stripe size
    out = "-c %d -S %s" % (c.stripe_count, format_size(c.stripe_bytes))
    return out + (" -p %s" % c.pool if c.pool else "")


def format_size(n):
    for suffix, unit in (("M", MIB), ("K", KIB)):
        if n % unit == 0:
            return "%d%s" % (n // unit, suffix)
    return str(n)


def dom(extent_bytes, stripe_count, stripe_bytes, pool=None):
    return Layout((
        Component(extent_bytes, Tier.MDT),
        Component(None, Tier.OST, stripe_count, stripe_bytes, pool),
    ))


def plain(stripe_count, stripe_bytes, pool=None):
    return Layout((Component(None, Tier.OST, stripe_count, stripe_bytes, pool),))
