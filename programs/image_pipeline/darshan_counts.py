import glob
import json
import os
import subprocess
import sys

PARSER = os.path.expanduser("~/opt/darshan-3.5.0/bin/darshan-parser")


def main(root, logdir, out):
    root = root.rstrip("/") + "/"
    opens, stats, logs = {}, {}, 0
    for log in sorted(glob.glob(os.path.join(logdir, "*.darshan"))):
        logs += 1
        text = subprocess.run([PARSER, log], capture_output=True, text=True).stdout
        for line in text.splitlines():
            parts = line.split("\t")
            if len(parts) < 6 or parts[0] != "POSIX":
                continue
            counter, value, name = parts[3], parts[4], parts[5]
            if not name.startswith(root):
                continue
            rel = name[len(root):]
            if counter == "POSIX_OPENS":
                opens[rel] = opens.get(rel, 0) + int(float(value))
            elif counter == "POSIX_STATS":
                stats[rel] = stats.get(rel, 0) + int(float(value))
    with open(out, "w") as fh:
        json.dump({"logs": logs, "root": root, "opens": opens, "stats": stats}, fh, indent=1)
    print("logs %d, files with opens %d, with stats %d" % (logs, len(opens), len(stats)))


if __name__ == "__main__":
    main(*sys.argv[1:4])
