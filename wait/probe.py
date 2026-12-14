import math
import os
import time

NS = time.perf_counter_ns
MIB = 1 << 20


def now_ns():
    return time.time_ns()


def monotonic_s():
    return time.monotonic()


def sleep_seconds(seconds):
    time.sleep(seconds)


def read_staged(path, chunk_bytes=MIB):
    # staged: a wide layout pays in fstat, DoM below the inline limit pays in open
    t0 = NS()
    fd = os.open(path, os.O_RDONLY)
    t1 = NS()
    os.fstat(fd)
    t2 = NS()
    block = os.pread(fd, chunk_bytes, 0)
    t3 = NS()
    read = len(block)
    while block:
        block = os.pread(fd, chunk_bytes, read)
        read += len(block)
    t4 = NS()
    os.close(fd)
    return {"open_ns": t1 - t0, "fstat_ns": t2 - t1, "first_read_ns": t3 - t2,
            "rest_read_ns": t4 - t3, "total_ns": t4 - t0, "bytes": read}


def write_staged(path, payload):
    # read write and fsync together: a buffered OST write defers its work to the fsync
    t0 = NS()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
    t1 = NS()
    os.write(fd, payload)
    t2 = NS()
    os.fsync(fd)
    t3 = NS()
    os.close(fd)
    return {"create_ns": t1 - t0, "write_ns": t2 - t1, "fsync_ns": t3 - t2,
            "durable_ns": t3 - t1, "total_ns": t3 - t0}


def write_buffered(path, payload):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)


def write_paths(paths, size_bytes):
    payload = b"x" * size_bytes
    for path in paths:
        with open(path, "wb") as fh:
            fh.write(payload)


def write_files(directory, count, size_bytes):
    write_paths([os.path.join(directory, "f%d" % i) for i in range(count)], size_bytes)


def nearest_rank(values, quantile):
    # no quantile the sample is too small to support
    if not values:
        return None
    if quantile > 0 and len(values) < int(round(1 / (1 - quantile))):
        return None
    ordered = sorted(values)
    # the inner round keeps 0.9 * 10 = 9.000000000000002 from ceiling to 10
    index = math.ceil(round(quantile * len(ordered), 9)) - 1
    return ordered[max(0, min(len(ordered) - 1, index))]
