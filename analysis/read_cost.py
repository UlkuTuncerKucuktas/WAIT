import csv
import json
import statistics as st

CONDITIONS = {"fresh": "out/ledgers/read_cost_fresh.jsonl", "delayed": "out/ledgers/read_cost_delayed.jsonl"}


def cells(path):
    by = {}
    for line in open(path):
        r = json.loads(line)
        by.setdefault((r["cell_arm"], r["cell_size_bytes"]), []).append(r)
    return by


def main():
    consts = json.load(open("constants.json"))
    costs = {"inline_limit_bytes": consts["inline_limit_bytes"],
             "a2_dom_saving_ns_by_size": consts["saved_ns_by_size"], "conditions": {}}
    body = []
    for cond, path in CONDITIONS.items():
        table = {}
        for (arm, size), got in sorted(cells(path).items(), key=lambda kv: (kv[0][1], kv[0][0])):
            median_ns = st.median(g["total_ns_p50"] for g in got)
            mean_ns = sum(g["total_ns_mean"] * g["files_read"] for g in got) / sum(g["files_read"] for g in got)
            body.append([cond, arm, size, len(got), round(st.median(g["age_s"] for g in got), 1),
                         round(median_ns), round(mean_ns)])
            table.setdefault(arm, {})[str(size)] = round(median_ns)
        costs["conditions"][cond] = {"total_ns": {k: dict(sorted(v.items(), key=lambda kv: int(kv[0])))
                                                  for k, v in sorted(table.items())}}
    with open("out/results/read_cost.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "arm", "size_bytes", "repeats", "age_s", "median_ns", "mean_ns"])
        w.writerows(body)
    with open("out/inputs/layout_costs.json", "w") as fh:
        json.dump(costs, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    main()
