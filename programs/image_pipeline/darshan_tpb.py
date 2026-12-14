import glob
import json
import os
import subprocess
import sys

PARSER = os.path.expanduser("~/opt/darshan-3.5.0/bin/darshan-parser")
TIME = ("POSIX_F_READ_TIME", "POSIX_F_WRITE_TIME", "POSIX_F_META_TIME")
BYTES = ("POSIX_BYTES_READ", "POSIX_BYTES_WRITTEN")


def main(logdir, key, out_path):
    files = {}
    logs = sorted(glob.glob(os.path.join(logdir, "*.darshan")))
    for log in logs:
        out = subprocess.run([PARSER, log], capture_output=True, text=True).stdout
        for line in out.splitlines():
            p = line.split("\t")
            if len(p) < 6 or p[0] != "POSIX" or key not in p[5]:
                continue
            if p[3] not in TIME + BYTES:
                continue
            name = key + p[5].split(key, 1)[1]
            t = files.setdefault(name, [0.0, 0])
            if p[3] in TIME:
                t[0] += float(p[4])
            else:
                t[1] += int(float(p[4]))
    classes = {}
    for n, (t, b) in files.items():
        c = n.split("/")[1]
        a = classes.setdefault(c, {"files": 0, "time_s": 0.0, "bytes": 0})
        a["files"] += 1
        a["time_s"] += t
        a["bytes"] += b
    for a in classes.values():
        a["ns_per_byte"] = round(a["time_s"] / a["bytes"] * 1e9, 3) if a["bytes"] else None
        a["time_s"] = round(a["time_s"], 6)
    with open(out_path, "w") as fh:
        json.dump({"logs": len(logs), "source": logdir, "classes": classes,
                   "files": {n: [round(t, 9), b] for n, (t, b) in sorted(files.items())}}, fh)
    print(len(logs), "logs,", len(files), "files")
    for c, a in sorted(classes.items()):
        print(c, a)


if __name__ == "__main__":
    main(*sys.argv[1:4])
