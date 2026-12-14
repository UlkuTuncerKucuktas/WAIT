import os
import statistics as st
from dataclasses import dataclass

from wait import lustre, probe
from wait.layout import KIB, MIB, dom, plain

SIZES_KIB = (4, 8, 12, 16, 32, 64, 80, 96, 112, 128, 160, 256)
FILES = 100

repeats = 3


@dataclass(frozen=True)
class Cell:
    arm: str
    size_bytes: int
    files: int = FILES
    chunk_bytes: int = MIB


cells = [Cell(arm, kib * KIB) for arm in ("dom2", "ost") for kib in SIZES_KIB]


def layout_for(cell):
    if cell.arm == "dom2":
        return dom(128 * KIB, 1, MIB)
    return plain(1, MIB)


def prepare(cell, workdir):
    lustre.setstripe(workdir, layout_for(cell))
    probe.write_files(workdir, cell.files, cell.size_bytes)


def measure(cell, workdir):
    granted = lustre.getstripe(os.path.join(workdir, "f0"))
    staged = [probe.read_staged(os.path.join(workdir, "f%d" % i),
                                cell.chunk_bytes) for i in range(cell.files)]

    row = {"files_read": len(staged), "granted_objects": granted.objects_allocated,
           "granted_dom_extent": granted.dom_extent_bytes,
           "granted_components": len(granted.components),
           "granted_instantiated": sum(c.instantiated for c in granted.components)}
    for stage in ("open_ns", "fstat_ns", "first_read_ns", "rest_read_ns", "total_ns"):
        cold = [s[stage] for s in staged]
        row["%s_p50" % stage] = st.median(cold)
        row["%s_p90" % stage] = probe.nearest_rank(cold, 0.90)
    return row
