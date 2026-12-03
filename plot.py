# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""Charts for the rayon-scan perf PR. Reads results.csv, writes light/dark PNGs."""
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch

HERE = Path(__file__).parent
DPI = 100  # layout is in logical px; saved at 2x
FONT = ["Helvetica Neue", "Arial", "DejaVu Sans"]

THEMES = {
    "light": dict(
        surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
        ramp=["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"],
    ),
    "dark": dict(
        surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
        ramp=["#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7"],
    ),
}
STAGES = ["main", "c1", "c2", "c3", "c4"]
STAGE_LABELS = [
    "main",
    "+ consume_iter fast path",
    "+ indexed phase 2",
    "+ parallel offsets",
    "+ parallel drop",
]


def load():
    rows = list(csv.DictReader(open(HERE / "results.csv")))
    for r in rows:
        for k in list(r):
            if k.endswith("_ms"):
                r[k] = float(r[k])
    return rows


def wrap(name):
    # "u64 add, 50M, with_min_len(n/64)" -> two lines at the first ", " after the op
    parts = name.split(", ")
    return parts[0] + "\n" + ", ".join(parts[1:])


def rounded_top_bar(ax, x0, width_px, y_top, px_per_x, px_per_y, color, radius_px=4):
    """Column from y=0 to y_top, 4px rounded data-end, square at the baseline."""
    w = width_px / px_per_x
    h = y_top
    rx = min(radius_px, width_px / 2) / px_per_x
    ry = min(radius_px / px_per_y, h)
    k = 0.5523  # bezier circle constant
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
    fig.text(24 / W, 1 - 22 / H, title, color=t["ink"], fontsize=15, fontweight="semibold",
             va="top", ha="left")
    fig.text(24 / W, 1 - 46 / H, subtitle, color=t["ink2"], fontsize=11, va="top", ha="left")


def style_axes(ax, t):
    ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    ax.spines["bottom"].set_linewidth(1)
    ax.tick_params(colors=t["ink2"], labelsize=10, length=0)


def chart_stages(rows, theme):
    t = THEMES[theme]
    W, H = 1200, 600
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=t["surface"])
    header(fig, t, "Each change, added in order: scan time relative to main",
           "Lower is better. Median of 3 rounds; Apple M4 Pro, 14 rayon threads.", W, H)

    # Legend row (always present for >= 2 series), swatch + text in ink.
    lx = 24
    for color, label in zip(t["ramp"], STAGE_LABELS):
        fig.patches.append(plt.Rectangle((lx / W, 1 - 86 / H), 12 / W, 12 / H, transform=fig.transFigure,
                                         facecolor=color, edgecolor="none"))
        txt = fig.text((lx + 18) / W, 1 - 80 / H, label, color=t["ink2"], fontsize=10.5, va="center")
        fig.canvas.draw()
        lx += 18 + txt.get_window_extent().width + 22

    left, right, top, bottom = 104, 24, 112, 74
    ax = fig.add_axes([left / W, bottom / H, (W - left - right) / W, (H - top - bottom) / H])
    style_axes(ax, t)
    n = len(rows)
    ax.set_xlim(-0.5, n - 0.5)
    ymax = 1.06
    ax.set_ylim(0, ymax)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1.0 = main"])
    ax.yaxis.grid(True, color=t["grid"], lw=1)
    ax.set_axisbelow(True)
    ax.set_xticks(range(n))
    ax.set_xticklabels([wrap(r["workload"]) for r in rows], color=t["ink"], fontsize=10)
    ax.tick_params(axis="x", pad=8)

    px_per_x = (W - left - right) / n
    px_per_y = (H - top - bottom) / ymax
    bar_px, gap_px = 20, 2
    group_px = len(STAGES) * bar_px + (len(STAGES) - 1) * gap_px
    for i, r in enumerate(rows):
        base = r["main_ms"]
        x_start = i - (group_px / 2) / px_per_x
        for j, s in enumerate(STAGES):
            rel = r[f"{s}_ms"] / base
            x0 = x_start + j * (bar_px + gap_px) / px_per_x
            rounded_top_bar(ax, x0, bar_px, rel, px_per_x, px_per_y, t["ramp"][j])
        # Selective direct label: overall speedup, centred on the final column
        # and lifted clear of its taller neighbour if there is one.
        final = max(r["c3_ms"], r["c4_ms"]) / base
        x_last = x_start + (len(STAGES) - 1) * (bar_px + gap_px) / px_per_x + (bar_px / 2) / px_per_x
        ax.text(x_last, final + 8 / px_per_y, f"{base / r['c4_ms']:.1f}×", ha="center", va="bottom",
                color=t["ink"], fontsize=10.5, fontweight="semibold")
    return fig


def chart_vs_sequential(rows, theme):
    t = THEMES[theme]
    W, H = 1200, 560
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=t["surface"])
    header(fig, t, "Speedup over sequential Iterator::scan: main vs. this PR",
           "Right of the line is faster than sequential. Log scale. Median of 3 rounds; "
           "Apple M4 Pro, 14 rayon threads.", W, H)
    c_main, c_pr = t["ramp"][0], t["ramp"][4]
    lx = 24
    for color, label in [(c_main, "main"), (c_pr, "perf/scan (this PR)")]:
        fig.add_artist(Line2D([(lx + 6) / W], [1 - 80 / H], transform=fig.transFigure, marker="o",
                              ms=10, color=color, mec="none", ls="none"))
        txt = fig.text((lx + 18) / W, 1 - 80 / H, label, color=t["ink2"], fontsize=10.5, va="center")
        fig.canvas.draw()
        lx += 18 + txt.get_window_extent().width + 22

    left, right, top, bottom = 250, 60, 110, 56
    ax = fig.add_axes([left / W, bottom / H, (W - left - right) / W, (H - top - bottom) / H])
    style_axes(ax, t)
    ax.spines["bottom"].set_visible(False)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 10)
    ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{x:g}×" for x in ticks])
    ax.minorticks_off()
    ax.xaxis.grid(True, color=t["grid"], lw=1)
    ax.set_axisbelow(True)
    n = len(rows)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r["workload"] for r in rows], color=t["ink"], fontsize=10.5)

    # Reference: sequential = 1x (solid hairline, a step darker than the grid).
    ax.axvline(1, color=t["axis"], lw=1.5, zorder=1)
    ax.text(1, -0.62, "sequential", ha="center", va="bottom", color=t["ink2"], fontsize=10)

    for i, r in enumerate(rows):
        s_main = r["sequential_ms"] / r["main_ms"]
        s_pr = r["sequential_ms"] / r["c4_ms"]
        ax.plot([s_main, s_pr], [i, i], color=t["axis"], lw=2, solid_capstyle="round", zorder=2)
        for v, c in [(s_main, c_main), (s_pr, c_pr)]:
            ax.plot([v], [i], "o", ms=10, color=c, mec=t["surface"], mew=2, zorder=3)
        # Selective direct label: this PR's value, outside the dot on the far side.
        side = 1 if s_pr >= s_main else -1
        ax.text(s_pr * (1.09 ** side), i, f"{s_pr:.1f}×", ha="left" if side > 0 else "right",
                va="center", color=t["ink"], fontsize=10.5, fontweight="semibold")
    return fig


def main():
    plt.rcParams["font.family"] = FONT
    rows = load()
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    for theme in THEMES:
        for name, fn in [("stages", chart_stages), ("vs-sequential", chart_vs_sequential)]:
            fig = fn(rows, theme)
            path = out / f"{name}-{theme}.png"
            fig.savefig(path, dpi=DPI * 2, facecolor=THEMES[theme]["surface"])
            plt.close(fig)
            print(path)


if __name__ == "__main__":
    sys.exit(main())
