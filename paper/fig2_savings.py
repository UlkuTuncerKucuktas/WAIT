import csv

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from style import GRID, WIDTH_IN, save, setup

RULES = ["default", "size", "counts", "tpb", "wait"]
NAMES = ["Default", "Size", "Counts", "Time per byte", "WAIT"]
HATCH = "#8C8C8C"


def medians(setting, metric):
    got = {r["rule"]: float(r["median"]) for r in csv.DictReader(open("out/results/timed_arms.csv"))
           if r["setting"] == setting and r["metric"] == metric}
    return [got[r] for r in RULES]


# The hatched part is the forcing wait in (a) and the cold read of the first evaluation pass in (b).
def panel(ax, total, part, xlabel, tag):
    y = range(len(RULES))
    ax.barh(y, total, height=0.62, color="#D9D9D9", zorder=2)
    ax.barh(y, part, height=0.62, color="white", edgecolor=HATCH, hatch="////", lw=0.6, zorder=3)
    ax.set_yticks(list(y), NAMES)
    for lab in ax.get_yticklabels():
        if lab.get_text() == "WAIT":
            lab.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.text(-0.02, 1.04, tag, transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")


def main():
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.45))
    panel(axes[0], medians("forcing", "step_loop_s"), medians("forcing", "forcing_wait_s"), "Step-loop time (s)", "(a)")
    panel(axes[1], medians("image_tiny", "total_s"), medians("image_tiny", "eval_cold_s"), "Total time (s)", "(b)")
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=2.0)
    fig.legend([Patch(facecolor="white", edgecolor=HATCH, hatch="////"), Patch(color="#D9D9D9")],
               ["waited-for part", "rest of the run"], loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False)
    save(fig, "fig2_savings")


if __name__ == "__main__":
    main()
