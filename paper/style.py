from pathlib import Path

import matplotlib as mpl

OUT = Path(__file__).resolve().parent / "figures"
WIDTH_IN = 14 / 2.54
TIER = {"DoM": "#1F4E79", "flash": "#6FA8DC", "disk": "#C0504D"}
TIER_PALE = {"DoM": "#DCE6F1", "flash": "#E3EEF8", "disk": "#F6E2E1"}
TEXT = "#202020"
GRID = "#D9D9D9"


def setup():
    mpl.rcParams.update({
        "font.family": "Arial",
        "font.size": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "axes.edgecolor": TEXT,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
