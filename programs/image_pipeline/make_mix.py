import json
import sys
import tarfile


def copy(src, part, out, stats):
    with tarfile.open(src) as t:
        for m in t.getmembers():
            p = m.name.split("/")
            if not m.isfile() or len(p) < 4 or p[1] != part:
                continue
            data = t.extractfile(m)
            m2 = tarfile.TarInfo("imagenette_mix/" + "/".join(p[1:]))
            m2.size, m2.mode, m2.mtime = m.size, 0o644, m.mtime
            out.addfile(m2, data)
            stats[part]["files"] += 1
            stats[part]["bytes"] += m.size


def main(train_tgz, val_tgz, out_tgz):
    stats = {"train": {"files": 0, "bytes": 0, "from": train_tgz},
             "val": {"files": 0, "bytes": 0, "from": val_tgz}}
    with tarfile.open(out_tgz, "w:gz", compresslevel=1) as out:
        copy(train_tgz, "train", out, stats)
        copy(val_tgz, "val", out, stats)
    print(json.dumps(stats))


if __name__ == "__main__":
    main(*sys.argv[1:4])
