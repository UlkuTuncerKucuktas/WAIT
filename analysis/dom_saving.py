import json
import statistics as st

# Inline data rides the open reply, so the first read is a small share of the DoM read time.
INLINE_SHARE = 0.25


def main():
    rows = [json.loads(l) for l in open("out/ledgers/dom_saving.jsonl") if l.strip()]
    by = {}
    for r in rows:
        by.setdefault((r["cell_arm"], r["cell_size_bytes"]), []).append(r)
    med = lambda arm, size, field: st.median(r[field] for r in by[(arm, size)])
    saved, inline = {}, []
    for size in sorted({s for a, s in by}):
        total = med("dom2", size, "total_ns_p50")
        if med("dom2", size, "first_read_ns_p50") / total < INLINE_SHARE:
            inline.append(size)
            saved[size] = round(med("ost", size, "total_ns_p50") - total)
    consts = json.load(open("constants.json"))
    consts.update({"inline_limit_bytes": max(inline), "saved_ns_by_size": saved,
                   "saved_ns_per_access": round(st.median(saved.values()))})
    with open("constants.json", "w") as fh:
        json.dump(consts, fh, indent=2, sort_keys=True)
        fh.write("\n")


if __name__ == "__main__":
    main()
