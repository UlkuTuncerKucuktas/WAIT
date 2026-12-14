import json
import os
import socket
import statistics as st
import sys

from wait import arms, lustre, menu, probe

SIZE = 64 * 1024
FILES = 1024


def paths(d):
    return [os.path.join(d, "p%04d" % i) for i in range(FILES)]


def read(path):
    t0 = probe.NS()
    fd = os.open(path, os.O_RDONLY)
    os.pread(fd, SIZE, 0)
    os.close(fd)
    return probe.NS() - t0


mode, d = sys.argv[1], sys.argv[2]
if mode == "write":
    os.makedirs(d)
    lustre.setstripe(d, menu.layout_of("disk", arms.constants()))
    probe.write_paths(paths(d), SIZE)
    lustre.flush(d)
else:
    ns = sorted(read(p) for p in paths(d))
    row = {"tag": os.path.basename(os.path.dirname(d)), "slurm_job": os.environ.get("SLURM_JOB_ID"),
           "host": socket.gethostname(), "measured_ns": probe.now_ns(), "files": FILES,
           "p50_ns": st.median(ns), "p90_ns": ns[int(0.9 * FILES)], "p99_ns": ns[int(0.99 * FILES)],
           "max_ns": ns[-1], "sum_ns": sum(ns)}
    with open(sys.argv[3], "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row))
