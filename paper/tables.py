import csv
from collections import defaultdict

R = "out/results/"
RULES = ("default", "size", "counts", "tpb", "wait")
SIZES = {4096: "4 KiB", 16384: "16 KiB", 65536: "64 KiB", 114688: "112 KiB", 262144: "256 KiB",
         1048576: "1 MiB", 4194304: "4 MiB"}


def rows(name):
    return list(csv.DictReader(open(R + name)))


def bold_min(values, fmt):
    low = min(round(v, 2 if fmt == "%.2f" else 1) for v in values)
    return [("\\textbf{%s}" if round(v, 2 if fmt == "%.2f" else 1) == low else "%s") % (fmt % v) for v in values]


def write(name, head, body):
    with open("paper/tables/%s.tex" % name, "w") as fh:
        fh.write("\\toprule\n%s \\\\\n\\midrule\n" % head)
        fh.writelines(" & ".join(r) + " \\\\\n" for r in body)
        fh.write("\\bottomrule\n")


def read_cost():
    cell = {(r["arm"], int(r["size_bytes"])): float(r["mean_ns"]) / 1e6
            for r in rows("read_cost.csv") if r["condition"] == "delayed"}
    write("table1_read_cost", "File size & DoM & Flash & Disk",
          [[SIZES[s]] + ["%.2f" % cell[(a, s)] for a in ("dom", "flash", "disk")] for s in SIZES])


def times():
    body = []
    t = {(r["scenario"], float(r["point"]), r["rule"]): float(r["time_ns"]) / 1e6 for r in rows("constructed.csv")}
    # The grid cells of Size and Counts exceed the S1 budget; Time per byte picks WAIT's placement.
    for r in rows("s1_budget.csv"):
        t[("s1", float(r["ranks"]), r["rule"])] = float(r["time_ns"]) / 1e6
        if r["rule"] == "wait":
            t[("s1", float(r["ranks"]), "tpb")] = float(r["time_ns"]) / 1e6
    for scen, point, label in (("s1", 4, "Barrier, 4 ranks"), ("s1", 16, "Barrier, 16 ranks"),
                               ("s1", 32, "Barrier, 32 ranks"), ("s2", 0.5, "Hidden, ratio 0.5"),
                               ("s2", 2.0, "Hidden, ratio 2"), ("s3", 32, "Deadline, 32 ranks")):
        body.append([label + " (ms)"] + bold_min([t[(scen, point, r)] for r in RULES], "%.1f"))
    m = {(r["setting"], r["rule"], r["metric"]): float(r["median"]) for r in rows("timed_arms.csv")}
    for setting, metric, label in (("forcing", "step_loop_s", "Forcing workload"),
                                   ("image_tiny", "total_s", "Small network"),
                                   ("image_mobilenet", "total_s", "MobileNet")):
        body.append([label + " (s)"] + bold_min([m[(setting, r, metric)] for r in RULES], "%.2f"))
    write("table2_times", "Workload & Default & Size & Counts & Time per byte & WAIT", body)


def paired():
    p = {(r["setting"], r["rule"]): r for r in rows("timed_paired.csv")}
    body = []
    for setting, label in (("forcing", "Forcing workload"), ("image_tiny", "Small network"),
                           ("image_mobilenet", "MobileNet")):
        # In the forcing workload Size, Counts and Time per byte share one placement and one test.
        rules = ("default", "same_layout") if setting == "forcing" else RULES[:4]
        line = [label]
        for rule in rules:
            r = p[(setting, rule)]
            cell = "%.1f [%.1f, %.1f]" % (float(r["saving_pct"]), float(r["ci95_lo_pct"]), float(r["ci95_hi_pct"]))
            faster = float(r["holm_p"]) <= 0.05 and float(r["saving"]) > 0
            line.append("\\textbf{%s}" % cell if faster else cell)
        if setting == "forcing":
            line[2] = "\\multicolumn{3}{c}{%s}" % line[2]
        body.append(line)
    write("table3_paired", "Setting & Default & Size & Counts & Time per byte", body)


def reader():
    names = {"claude-opus-5": "Opus", "claude-sonnet-5": "Sonnet"}
    right, same = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for r in rows("readings.csv"):
        k = (r["set"], "all" if r["set"] == "workloads" else r["reader"])
        right[k][0] += int(r["answers"])
        right[k][1] += int(r["right"])
    for r in rows("readings_placement.csv"):
        k = (r["set"], "all" if r["set"] == "workloads" else r["reader"])
        same[k][0] += 1
        same[k][1] += r["same_placement"] == "True"
    order = [("workloads", "all", "S1 to S3", "Opus and Sonnet")]
    order += [("variants", m, "22 variants of S1 to S3", names[m]) for m in names]
    order += [("s6", m, "Forcing workload", names[m]) for m in names]
    order += [("image_mix", m, "Image pipeline", names[m]) for m in names]
    write("table4_reader", "Programs & Reader & Readings & Properties right (\\%) & Same placement",
          [[label, reader_name, str(same[(s, m)][0]), "%.1f" % (100 * right[(s, m)][1] / right[(s, m)][0]),
            "%d/%d" % (same[(s, m)][1], same[(s, m)][0])] for s, m, label, reader_name in order])


if __name__ == "__main__":
    read_cost()
    times()
    paired()
    reader()
