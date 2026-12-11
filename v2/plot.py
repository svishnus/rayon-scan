# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""Charts for the rayon-scan perf PR (on top of #6).

Reads data/stages.txt and data/final.txt (lines `rev|round|workload|ms`),
writes results.csv and light/dark PNGs.
"""
import collections
import csv
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath

HERE = Path(__file__).parent
DPI = 100  # layout is in logical px; saved at 2x
FONT = ["Helvetica Neue", "Arial", "DejaVu Sans"]

THEMES = {
    "light": dict(
        surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
        ramp=["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"],
        series="#257de0",
    ),
    "dark": dict(
        surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
        ramp=["#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7"],
        series="#338ced",
    ),
}

MAIN = "3e0f1fc"
STAGES = [MAIN, "2a25496", "61b0ea4", "a4e608b", "292c1ac"]
STAGE_LABELS = ["main", "+ consume_iter", "+ phase-2 min_len", "+ parallel offsets", "+ parallel drop"]
FINAL = "292c1ac"
FINAL_ALIASES = {"zip": FINAL}  # the harness's name for the same code

# Workloads shown in the stages chart, with display names.
STAGE_ROWS = [
    ("add 10k,min_len100 scan", "u64 add, 10k\nwith_min_len(100)"),
    ("add 100k scan", "u64 add\n100k"),
    ("add 1M scan", "u64 add\n1M"),
    ("64x64 2k scan", "64×64 matmul\n2k"),
    ("64x64 2k uncached", "64×64 matmul\n2k, scan_uncached"),
    ("Box 2M scan", "Box<u64> add\n2M"),
]


def pretty(w):
    """Harness workload name -> display name for the all-workloads chart."""
    w = (w.replace("add ", "u64 add, ").replace("64x64 2k", "64×64 matmul, 2k")
          .replace("2x2 10M", "2×2 matmul, 10M").replace("Box 2M", "Box<u64> add, 2M")
          .replace(",min_len100", ", with_min_len(100)").replace(",min_len n/64", ", with_min_len(n/64)"))
    head, path = w.rsplit(" ", 1)
    return f"{head} · {'scan_uncached' if path == 'uncached' else path}"


def load(name):
    d = collections.defaultdict(dict)  # (workload, rev) -> {round: ms}
    order = []
    for line in open(HERE / "data" / name):
        rev, rnd, w, ms = line.strip().split("|")
        rev = FINAL_ALIASES.get(rev, rev)
        d[(w, rev)][int(rnd)] = float(ms)
        if w not in order:
            order.append(w)
    return d, order


def rounded_top_bar(ax, x0, width_px, y_top, px_per_x, px_per_y, color, radius_px=4):
    """Column from y=0 to y_top, 4px rounded data-end, square at the baseline."""
    w = width_px / px_per_x
    h = y_top
    rx = min(radius_px, width_px / 2) / px_per_x
    ry = min(radius_px / px_per_y, h)
    k = 0.5523
    verts = [
        (x0, 0), (x0, h - ry),
        (x0, h - ry + k * ry), (x0 + rx - k * rx, h), (x0 + rx, h),
        (x0 + w - rx, h),
        (x0 + w - rx + k * rx, h), (x0 + w, h - ry + k * ry), (x0 + w, h - ry),
        (x0 + w, 0), (x0, 0),
    ]
    codes = [MPath.MOVETO, MPath.LINETO,
             MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
             MPath.LINETO,
             MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
             MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", lw=0))


def header(fig, t, title, subtitle, W, H):
    fig.text(24 / W, 1 - 22 / H, title, color=t["ink"], fontsize=15, fontweight="bold",
             va="top", ha="left")
    fig.text(24 / W, 1 - 46 / H, subtitle, color=t["ink2"], fontsize=11, va="top", ha="left")


def style_axes(ax, t):
    ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    ax.spines["bottom"].set_linewidth(1)
    ax.tick_params(colors=t["ink2"], labelsize=10, length=0)


def chart_stages(stages, theme):
    t = THEMES[theme]
    W, H = 1200, 600
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=t["surface"])
    header(fig, t, "Each commit, added in order: time relative to main",
           "Lower is better. Median of 3 rounds, stage order rotated. Overall speedups: see the next chart. Apple M4 Pro, 14 rayon threads.",
           W, H)

    lx = 24
    for color, label in zip(t["ramp"], STAGE_LABELS):
        fig.patches.append(plt.Rectangle((lx / W, 1 - 86 / H), 12 / W, 12 / H,
                                         transform=fig.transFigure, facecolor=color, edgecolor="none"))
        txt = fig.text((lx + 18) / W, 1 - 80 / H, label, color=t["ink2"], fontsize=10.5, va="center")
        fig.canvas.draw()
        lx += 18 + txt.get_window_extent().width + 22

    left, right, top, bottom = 104, 24, 112, 74
    ax = fig.add_axes([left / W, bottom / H, (W - left - right) / W, (H - top - bottom) / H])
    style_axes(ax, t)
    n = len(STAGE_ROWS)
    ax.set_xlim(-0.5, n - 0.5)
    ymax = 1.06
    ax.set_ylim(0, ymax)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1.0 = main"])
    ax.yaxis.grid(True, color=t["grid"], lw=1)
    ax.set_axisbelow(True)
    ax.set_xticks(range(n))
    ax.set_xticklabels([label for _, label in STAGE_ROWS], color=t["ink"], fontsize=10)
    ax.tick_params(axis="x", pad=8)

    px_per_x = (W - left - right) / n
    px_per_y = (H - top - bottom) / ymax
    bar_px, gap_px = 22, 2
    group_px = len(STAGES) * bar_px + (len(STAGES) - 1) * gap_px
    for i, (w, _) in enumerate(STAGE_ROWS):
        med = {s: st.median(stages[(w, s)].values()) for s in STAGES}
        base = med[MAIN]
        x_start = i - (group_px / 2) / px_per_x
        for j, s in enumerate(STAGES):
            x0 = x_start + j * (bar_px + gap_px) / px_per_x
            rounded_top_bar(ax, x0, bar_px, med[s] / base, px_per_x, px_per_y, t["ramp"][j])
    return fig


def chart_all(final, order, theme):
    t = THEMES[theme]
    n = len(order)
    row_px = 26
    left, right, top, bottom = 330, 70, 104, 48
    W = 1200
    H = top + bottom + n * row_px
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=t["surface"])
    header(fig, t, "This PR vs. main, every workload measured",
           "Speedup = main time / PR time. Dot: median of 5 alternating rounds; "
           "line: range of the per-round ratios. Log scale.", W, H)

    ax = fig.add_axes([left / W, bottom / H, (W - left - right) / W, (H - top - bottom) / H])
    style_axes(ax, t)
    ax.spines["bottom"].set_visible(False)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 2.6)
    ticks = [0.8, 0.9, 1, 1.25, 1.5, 2, 2.5]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{x:g}×" for x in ticks])
    ax.minorticks_off()
    ax.xaxis.grid(True, color=t["grid"], lw=1)
    ax.set_axisbelow(True)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks(range(n))
    ax.set_yticklabels([pretty(w) for w in order], color=t["ink"], fontsize=10)

    ax.axvline(1, color=t["axis"], lw=1.5, zorder=1)
    ax.text(1, -0.75, "same as main", ha="center", va="bottom", color=t["ink2"], fontsize=10)

    for i, w in enumerate(order):
        m, p = final[(w, MAIN)], final[(w, FINAL)]
        ratios = [m[r] / p[r] for r in m if r in p]
        speedup = st.median(m.values()) / st.median(p.values())
        ax.plot([min(ratios), max(ratios)], [i, i], color=t["series"], lw=2, alpha=0.45,
                solid_capstyle="round", zorder=2)
        ax.plot([speedup], [i], "o", ms=9, color=t["series"], mec=t["surface"], mew=2, zorder=3)
        if speedup >= 1.05:  # selective labels: only the rows that moved
            ax.text(max(max(ratios), speedup) * 1.03, i, f"{speedup:.2f}×", ha="left", va="center",
                    color=t["ink"], fontsize=10, fontweight="bold")
    return fig


def write_csv(stages, final, order):
    with open(HERE / "results.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["workload"] + [f"{s}_ms" for s in STAGES] + ["final_main_ms", "final_pr_ms", "speedup"])
        for w in order:
            row = [w] + [f"{st.median(stages[(w, s)].values()):.4f}" for s in STAGES]
            m, p = st.median(final[(w, MAIN)].values()), st.median(final[(w, FINAL)].values())
            out.writerow(row + [f"{m:.4f}", f"{p:.4f}", f"{m / p:.3f}"])


def main():
    plt.rcParams["font.family"] = FONT
    stages, order = load("stages.txt")
    final, _ = load("final.txt")
    write_csv(stages, final, order)
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    for theme in THEMES:
        for name, fig in [("stages", chart_stages(stages, theme)), ("vs-main", chart_all(final, order, theme))]:
            path = out / f"{name}-{theme}.png"
            fig.savefig(path, dpi=DPI * 2, facecolor=THEMES[theme]["surface"])
            plt.close(fig)
            print(path)


if __name__ == "__main__":
    sys.exit(main())
