import json
import os
import statistics as st
from dataclasses import dataclass

from wait import lustre, probe
from wait.layout import KIB, MIB, dom, plain

SIZES_KIB = (4, 16, 64, 112, 256, 1024, 4096)
SMALL_FILES = 100
LARGE_FILES = 30

repeats = 3


@dataclass(frozen=True)
class Cell:
    arm: str
    size_bytes: int
    chunk_bytes: int = MIB

    @property
    def files(self):
        return SMALL_FILES if self.size_bytes <= 256 * KIB else LARGE_FILES


cells = [Cell(arm, kib * KIB) for kib in SIZES_KIB for arm in ("dom", "flash", "disk")]


def layout_for(cell):
    if cell.arm == "dom":
        return dom(128 * KIB, 1, MIB, "flash")
    return plain(1, MIB, cell.arm)


def prepare(cell, workdir):
    lustre.setstripe(workdir, layout_for(cell))
    probe.write_files(workdir, cell.files, cell.size_bytes)


def measure(cell, workdir):
    with open(os.path.join(workdir, "provenance.json")) as fh:
        written = json.load(fh)["written_ns"]
    age_s = (probe.now_ns() - written) / 1e9
    granted = lustre.getstripe(os.path.join(workdir, "f0"))
    staged = [probe.read_staged(os.path.join(workdir, "f%d" % i), cell.chunk_bytes)
              for i in range(cell.files)]
    row = {"files_read": len(staged), "age_s": round(age_s, 1),
           "delay_s": int(os.environ.get("WAIT_POOL_DELAY_S", "0")),
           "granted_objects": granted.objects_allocated,
           "granted_dom_extent": granted.dom_extent_bytes,
           "granted_pools": sorted({c.pool for c in granted.components if c.pool})}
    for stage in ("open_ns", "fstat_ns", "first_read_ns", "rest_read_ns", "total_ns"):
        cold = [s[stage] for s in staged]
        row["%s_p50" % stage] = st.median(cold)
        row["%s_p90" % stage] = probe.nearest_rank(cold, 0.90)
        row["%s_mean" % stage] = st.mean(cold)
    return row
