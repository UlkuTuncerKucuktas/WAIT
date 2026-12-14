import re
import shlex
import subprocess
from dataclasses import dataclass
from typing import Optional, Tuple

CLIENT_PARAMS = (
    "llite.*.max_read_ahead_mb", "llite.*.max_read_ahead_per_file_mb",
    "llite.*.max_read_ahead_whole_mb", "llite.*.statahead_max",
    "osc.*.max_rpcs_in_flight", "osc.*.max_pages_per_rpc",
    "osc.*.short_io_bytes", "mdc.*.mdc_dom_min_repsize",
)


class LustreError(RuntimeError):
    pass


def _run(argv):
    # off a Lustre client the binaries are missing and the counters read as absent
    try:
        return subprocess.run(argv, capture_output=True, text=True)
    except FileNotFoundError:
        return subprocess.CompletedProcess(argv, 127, "", "%s not found" % argv[0])


@dataclass(frozen=True)
class GrantedComponent:
    end_bytes: Optional[int]
    stripe_count: int
    stripe_bytes: int
    pattern: str
    pool: Optional[str]
    instantiated: bool
    objects: int

    @property
    def is_mdt(self):
        return "mdt" in self.pattern


@dataclass(frozen=True)
class Granted:
    composite: bool
    components: Tuple[GrantedComponent, ...]

    @property
    def is_dom(self):
        return bool(self.components) and self.components[0].is_mdt

    @property
    def dom_extent_bytes(self):
        return self.components[0].end_bytes if self.is_dom else 0

    @property
    def objects_allocated(self):
        return sum(c.objects for c in self.components if c.instantiated)


def _int(text, field, default=None):
    m = re.search(r"%s:\s+(-?\d+)" % re.escape(field), text)
    return int(m.group(1)) if m else default


def _pool(text):
    m = re.search(r"lmm_pool:\s+(\S+)", text)
    return m.group(1) if m else None


def _pattern(text):
    m = re.search(r"lmm_pattern:\s+(\S+)", text)
    return m.group(1) if m else ""


def _objects(text, stripe_count):
    # a plain layout prints an obdidx table, a composite one prints l_ost_idx lines
    rows = sum(1 for l in text.splitlines()
               if len(l.split()) == 4 and l.split()[0].isdigit())
    listed = len(re.findall(r"l_ost_idx:", text))
    return rows or listed or (stripe_count if stripe_count > 0 else 0)


def parse_getstripe(raw):
    if "lcm_entry_count" not in raw:
        count = _int(raw, "lmm_stripe_count", 0)
        comp = GrantedComponent(
            end_bytes=None, stripe_count=count,
            stripe_bytes=_int(raw, "lmm_stripe_size", 0), pattern=_pattern(raw),
            pool=_pool(raw), instantiated=True, objects=_objects(raw, count))
        return Granted(False, (comp,))

    blocks = re.split(r"\n(?=[ \t]*lcme_id:)", raw)[1:]
    components = []
    for b in blocks:
        end = None if re.search(r"e_end:\s+EOF", b) else _int(b, "lcme_extent.e_end")
        pattern = _pattern(b)
        components.append(GrantedComponent(
            end_bytes=end, stripe_count=_int(b, "lmm_stripe_count", 0),
            stripe_bytes=_int(b, "lmm_stripe_size", 0), pattern=pattern, pool=_pool(b),
            instantiated=bool(re.search(r"lcme_flags:\s+init\b", b)),
            objects=0 if "mdt" in pattern else _objects(b, 0)))
    return Granted(True, tuple(components))


def getstripe(path):
    r = _run(["lfs", "getstripe", str(path)])
    if r.returncode:
        raise LustreError("getstripe %s: %s" % (path, r.stderr.strip()))
    return parse_getstripe(r.stdout)


def setstripe(path, layout):
    # returns what was granted: a value above a server limit is truncated, not refused
    r = _run(["lfs", "setstripe"] + layout.spec().split() + [str(path)])
    if r.returncode:
        raise LustreError("setstripe %s: %s" % (layout.spec(), r.stderr.strip()))
    return getstripe(path)


def flush_paths(paths):
    # -n 1: lfs data_version -w given several files flushes only the first
    if not paths:
        return
    r = subprocess.run("xargs -0 -r -P 32 -n 1 lfs data_version -w > /dev/null",
                       input="\0".join(str(p) for p in paths) + "\0",
                       shell=True, text=True, capture_output=True)
    _check_flush(r, "%d files" % len(paths))


def flush(directory):
    # closing a file leaves its pages warm, and a warm read hides the tier
    r = subprocess.run(
        "find %s -type f -print0 | xargs -0 -r -P 32 -n 1 lfs data_version -w"
        " > /dev/null" % shlex.quote(str(directory)),
        shell=True, text=True, capture_output=True)
    _check_flush(r, directory)


def _check_flush(result, what):
    if result.returncode != 0:
        raise RuntimeError("flush of %s failed: %s"
                           % (what, (result.stderr or "").strip()[:500]))


@dataclass(frozen=True)
class Counters:
    ost_bulk_rpcs: int
    mdc_intent_locks: int
    osc_cached_mb: int

    def __sub__(self, other):
        return Counters(self.ost_bulk_rpcs - other.ost_bulk_rpcs,
                        self.mdc_intent_locks - other.mdc_intent_locks,
                        self.osc_cached_mb - other.osc_cached_mb)


def _param(pattern):
    return _run(["lctl", "get_param", "-n", pattern]).stdout


def parse_rpc_stats(text):
    # only the pages per rpc histogram, once per OSC: the others repeat the same total
    total, inside = 0, False
    for line in text.splitlines():
        if "pages per rpc" in line:
            inside = True
            continue
        if not inside:
            continue
        head, sep, rest = line.partition(":")
        if not sep or not head.strip().isdigit() or "|" not in rest:
            inside = False
            continue
        total += int(rest.split("|")[0].split()[0])
    return total


def parse_md_stats(text, field="intent_lock"):
    # stat() registers as intent_lock, not getattr
    total = 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == field:
            total += int(parts[1])
    return total


def parse_cached_mb(text):
    return sum(int(m.group(1)) for m in re.finditer(r"used_mb:\s+(\d+)", text))


def counters():
    return Counters(parse_rpc_stats(_param("osc.*.rpc_stats")),
                    parse_md_stats(_param("mdc.*.md_stats")),
                    parse_cached_mb(_param("osc.*.osc_cached_mb")))


def client_params():
    out = {}
    for p in CLIENT_PARAMS:
        values = _param(p).split()
        out[p.split(".")[-1]] = values[0] if values else None
    return out
