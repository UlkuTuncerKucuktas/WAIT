import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from style import OUT, TEXT, TIER, TIER_PALE, setup

W, H = 14 / 2.54, 6.85
MUTED, RULE, CODE_BG = "#555555", "#C4C4C4", "#F4F4F4"
FS = 10

setup()
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, W), ylim=(H, 0))
ax.axis("off")


def text(x, y, s, weight="normal", color=TEXT, ha="left", fontsize=FS, **kw):
    return ax.text(x, y, s, fontsize=fontsize, fontweight=weight, color=color, ha=ha, va="center",
                   linespacing=1.05, **kw)


def line(x0, y0, x1, y1, color=TEXT, lw=.7):
    ax.plot([x0, x1], [y0, y1], color=color, lw=lw, solid_capstyle="butt", zorder=3)


def rect(x, y, w, h, fc, ec="none", lw=.7, z=1):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=lw, zorder=z))


def arrow(x0, y0, x1, y1, color=TEXT):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                 linewidth=.8, color=color, shrinkA=0, shrinkB=0, zorder=4))


LX, RX = .04, W - .04

# (a) what the model reads
text(LX, .12, "(a)", "bold")
code = [("for r in range(rounds):", False), ("    barrier.wait()", False),
        ("    read(manifest(workdir, r))", True), ("    barrier.wait()", False),
        ("    for i in range(sidecars_per_rank):", True), ("        read(sidecar(workdir, me, i))", True)]
cy0, lh = .38, .19
rect(LX, cy0 - .13, RX - LX, len(code) * lh + .07, CODE_BG)
for k, (s, tint) in enumerate(code):
    y = cy0 + k * lh
    if tint and "read(" in s:
        rect(LX, y - lh / 2 + .01, RX - LX, lh - .02, "#E6E6E6", z=1.5)
    ax.text(LX + .08, y, s, fontsize=FS, family="Menlo", va="center", zorder=3)

# (b) what it answers
text(LX, 1.66, "(b)", "bold")
cols = [(LX + 1.15, "regime"), (LX + 2.15, "ranks waiting"), (LX + 3.25, "deadline"), (LX + 4.45, "accesses")]
hy = 1.66
for x, h in cols:
    text(x, hy, h, color=MUTED, ha="center")
line(LX, hy + .14, RX, hy + .14, RULE, .55)
for k, (name, vals) in enumerate([("manifest", ["blocking", "all", "no", "once"]),
                                  ("sidecar", ["blocking", "one", "no", "every round"])]):
    y = hy + .32 + k * .24
    text(LX, y, name, "bold")
    for (x, _), v in zip(cols, vals):
        text(x, y, v, "bold" if v in ("all", "one") else "normal", ha="center")
line(LX, 2.42, RX, 2.42, RULE, .55)

# (c) how WAIT places each file type
text(LX, 2.6, "(c)", "bold")
DX0, DX1 = LX, LX + 1.0           # site default, left
TX0, TX1 = RX - 1.2, RX           # fast tiers, right
SX0, SX1 = DX1 + .4, TX0 - .4     # decision spine
SC = (SX0 + SX1) / 2
top, bot = 2.75, 5.45
rect(DX0, top, DX1 - DX0, bot - top, TIER_PALE["disk"])
text((DX0 + DX1) / 2, top + .16, "Site default", "bold", TIER["disk"], ha="center")
text((DX0 + DX1) / 2, top + .38, "disk or flash", color=TIER["disk"], ha="center")
rect(TX0, top, TX1 - TX0, bot - top, TIER_PALE["DoM"])
text((TX0 + TX1) / 2, top + .16, "Fast tiers", "bold", TIER["DoM"], ha="center")
text((TX0 + TX1) / 2, top + .38, "within budget", color=TIER["DoM"], ha="center")

BH = .28


def box(y, label):
    rect(SX0, y - BH / 2, SX1 - SX0, BH, "white", TEXT, lw=.7, z=2)
    text(SC, y, label, ha="center")


def side(y, x0, x1, word, color):
    arrow(x0, y, x1, y, color)
    text((x0 + x1) / 2, y - .12, word, color=color, ha="center", fontsize=8.5)


ys = [3.5, 3.95, 4.4, 4.85]
for a, b in zip(ys, ys[1:]):
    arrow(SC, a + BH / 2, SC, b - BH / 2)
box(ys[0], "Read hidden by compute?")
side(ys[0], SX0, DX1, "yes", TIER["disk"])
text((DX0 + DX1) / 2, ys[0], "chunks, tiles", ha="center")
box(ys[1], "Deadline? Smallest first")
side(ys[1], SX1, TX0, "yes", TIER["DoM"])
text((TX0 + TX1) / 2, ys[1], "index (DoM)", ha="center")
box(ys[2], "Others: (type, tier) pairs by score (d)")
box(ys[3], "Room on the pair's tier?")
side(ys[3], SX1, TX0, "yes", TIER["DoM"])
text((TX0 + TX1) / 2, ys[3] - .12, "manifests (DoM)", ha="center")
text((TX0 + TX1) / 2, ys[3] + .12, "forcing files (flash)", ha="center")
ax.add_patch(FancyArrowPatch((SX0, ys[3]), (SX0, ys[2]), arrowstyle="-|>", mutation_scale=7, linewidth=.8,
                             color=TEXT, shrinkA=0, shrinkB=0, zorder=4, connectionstyle="arc3,rad=-.9"))
text(SX0 - .25, (ys[2] + ys[3]) / 2, "no", ha="right", fontsize=8.5)
yl = ys[3] + .38
line(SC, ys[3] + BH / 2, SC, yl, TIER["disk"], .8)
arrow(SC, yl, DX1, yl, TIER["disk"])
text((SC + DX1) / 2, yl - .12, "no pair left", color=TIER["disk"], ha="center", fontsize=8.5)
text((DX0 + DX1) / 2, yl, "sidecars", ha="center")

# (d) how the score is estimated
line(LX, 5.58, RX, 5.58, RULE, .55)
ty = 5.75
text(LX, ty, "(d)  Score =", "bold")
TC = [1.85, 2.95, 4.0, 5.0]
for x, t in zip(TC, ["time saved", "× ranks", "× reads", "÷ bytes"]):
    text(x, ty, t, "bold", ha="center")
for x, s in zip(TC, ["per tier, by size,\nmeasured once", "waiting", "reaching\nLustre", "on the tier"]):
    text(x, ty + .3, s, color=MUTED, ha="center")
line(LX, ty + .53, RX, ty + .53, RULE, .55)
for k, (name, vals) in enumerate([("manifest", ["same", "all", "1", "4 KiB"]),
                                  ("sidecar", ["same", "one", "1, then cached", "4 KiB"])]):
    y = ty + .7 + k * .22
    text(LX, y, name, "bold")
    for x, v in zip(TC, vals):
        text(x, y, v, "bold" if v in ("all", "one") else "normal", ha="center")

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
for i, item in enumerate(ax.texts):
    bb = item.get_window_extent(renderer)
    assert fig.bbox.contains(bb.x0, bb.y0) and fig.bbox.contains(bb.x1, bb.y1), item.get_text()
    for other in ax.texts[i + 1:]:
        assert not bb.overlaps(other.get_window_extent(renderer)), (item.get_text(), other.get_text())
fig.savefig(OUT / "fig1_placement.pdf", facecolor="white")
