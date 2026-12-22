# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""Charts for the rayon-scan perf PR, measured on a 2-socket Xeon.

Reads data/sweep.txt (`threads|rev|round|workload|ms`) and, if present,
data/stages.txt (same format, one rev per commit). Writes results.csv,
stages.csv and light/dark PNGs next to this file.
"""
import collections
import csv
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
DPI = 100  # layout is in logical px; saved at 2x
FONT = ["DejaVu Sans"]
MACHINE = "2× Xeon Platinum 8380 (80 cores, 160 hardware threads)"

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  pr="#257de0", main="#f47230",
                  ramp=["#84b9f3", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 pr="#338ced", main="#e76624",
                 ramp=["#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]),
}

MAIN, PR = "3e0f1fc", "8d987df"
STAGES = [MAIN, "2a25496", "61b0ea4", "a4e608b", "382a8b0", PR]
STAGE_LABELS = ["main", "+ consume_iter", "+ phase-2 min_len", "+ parallel offsets", "+ parallel drop", "+ cheap ops stay sequential (PR)"]
THREADS = [14, 40, 80, 160]
THREAD_NOTES = {14: "part of one socket", 40: "one full socket", 80: "both sockets", 160: "both sockets + SMT"}

SCALING_ROWS = [
    ("64x64 2k scan", "64×64 matmul, 2k"),
    ("Box 2M scan", "Box<u64> add, 2M"),
    ("add 10k,min_len100 scan", "u64 add, 10k, with_min_len(100)"),
    ("add 100k scan", "u64 add, 100k"),
    ("add 1M scan", "u64 add, 1M"),
    ("add 50M scan", "u64 add, 50M"),
]


def pretty(w):
    w = (w.replace("add ", "u64 add, ").replace("64x64 2k", "64×64 matmul, 2k")
          .replace("2x2 10M", "2×2 matmul, 10M").replace("Box 2M", "Box<u64> add, 2M")
          .replace(",min_len100", ", with_min_len(100)").replace(",min_len n/64", ", with_min_len(n/64)"))
    head, path = w.rsplit(" ", 1)
    return f"{head} · {'scan_uncached' if path == 'uncached' else path}"


def load(name):
    d = collections.defaultdict(dict)  # (threads, workload, rev) -> {round: ms}
    order = []
    for line in open(HERE / "data" / name):
        t, rev, rnd, w, ms = line.strip().split("|")
        d[(int(t), w, rev)][int(rnd)] = float(ms)
        if w not in order:
            order.append(w)
    return d, order


def compare(d, t, w, rev=PR):
    """Median of per-round main/rev ratios, their range, and rounds where rev was faster."""
    m, p = d[(t, w, MAIN)], d[(t, w, rev)]
    ratios = [m[r] / p[r] for r in sorted(m) if r in p]
    return st.median(ratios), min(ratios), max(ratios), sum(r > 1 for r in ratios), len(ratios)


def moved(c):
    """At least 5% off main, and every round agrees on the direction."""
    s, lo, hi, _, _ = c
    return (s >= 1.05 and lo > 1) or (s <= 0.95 and hi < 1)


def header(fig, t, title, subtitle, W, H):
    fig.text(24 / W, 1 - 22 / H, title, color=t["ink"], fontsize=15, fontweight="bold", va="top")
    fig.text(24 / W, 1 - 48 / H, subtitle, color=t["ink2"], fontsize=10.5, va="top")


def style(ax, t):
    ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    ax.tick_params(colors=t["ink2"], labelsize=9.5, length=0)
    ax.set_axisbelow(True)


def chart_speedup(d, order, theme):
    t = THEMES[theme]
    n, row = len(order), 25
    left, right, top, bottom, gap = 390, 24, 128, 40, 22
    W, H = 1580, top + bottom + n * row
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=t["surface"])
    rounds = len(d[(THREADS[0], order[0], MAIN)])
    header(fig, t, "This PR vs. main, by rayon thread count",
           f"Speedup = main time / PR time, log scale. Dot: median of {rounds} alternating rounds; line: range over rounds. "
           f"Labeled where it moved at least 5% in the same direction every round.\n{MACHINE}.", W, H)
    pw = (W - left - right - gap * (len(THREADS) - 1)) / len(THREADS)
    for k, th in enumerate(THREADS):
        ax = fig.add_axes([(left + k * (pw + gap)) / W, bottom / H, pw / W, (H - top - bottom) / H])
        style(ax, t)
        ax.spines["bottom"].set_visible(False)
        ax.set_xscale("log")
        ax.set_xlim(0.6, 15)
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xticklabels(["1×", "2×", "4×", "8×"])
        ax.minorticks_off()
        ax.xaxis.grid(True, color=t["grid"], lw=1)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks(range(n))
        ax.set_yticklabels([pretty(w) for w in order] if k == 0 else [], color=t["ink"], fontsize=10)
        ax.axvline(1, color=t["axis"], lw=1.5, zorder=1)
        ax.text(0, 1 + 22 / (n * row), f"{th} threads", transform=ax.transAxes, color=t["ink"],
                fontsize=11, fontweight="bold", va="bottom")
        ax.text(0, 1 + 7 / (n * row), THREAD_NOTES[th], transform=ax.transAxes, color=t["ink2"], fontsize=9.5, va="bottom")
        for i, w in enumerate(order):
            c = compare(d, th, w)
            s, lo, hi, _, _ = c
            ax.plot([lo, hi], [i, i], color=t["pr"], lw=2, alpha=0.45, solid_capstyle="round", zorder=2)
            ax.plot([s], [i], "o", ms=8.5, color=t["pr"], mec=t["surface"], mew=1.5, zorder=3)
            if moved(c):
                ax.text(max(hi, s) * 1.1, i, f"{s:.2f}×", va="center", color=t["ink"], fontsize=9.5, fontweight="bold")
    return fig


def chart_scaling(d, theme):
    t = THEMES[theme]
    cols, rows = 3, 2
    left, right, top, bottom, gx, gy, ph = 56, 28, 158, 52, 62, 74, 200
    W, H = 1200, top + bottom + rows * ph + (rows - 1) * gy
    pw = (W - left - right - gx * (cols - 1)) / cols
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=t["surface"])
    header(fig, t, "Time per scan as threads are added", "Milliseconds, lower is better; each panel has its own scale. "
           f"Median over rounds; bars: range. All panels use scan on an indexed input.\n{MACHINE}.", W, H)
    handles = [Line2D([], [], color=t[k], lw=2, marker="o", ms=7, label=lab) for k, lab in (("main", "main"), ("pr", "this PR"))]
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(16 / W, 1 - 78 / H), ncol=2, frameon=False, fontsize=10.5)
    for x in leg.get_texts():
        x.set_color(t["ink2"])
    xs = range(len(THREADS))
    for i, (w, label) in enumerate(SCALING_ROWS):
        r, c = divmod(i, cols)
        y0 = bottom + (rows - 1 - r) * (ph + gy)
        ax = fig.add_axes([(left + c * (pw + gx)) / W, y0 / H, pw / W, ph / H])
        style(ax, t)
        ax.yaxis.grid(True, color=t["grid"], lw=1)
        ax.set_title(label, loc="left", color=t["ink"], fontsize=11, fontweight="bold", pad=10)
        for key, rev in (("main", MAIN), ("pr", PR)):
            vals = [list(d[(th, w, rev)].values()) for th in THREADS]
            med = [st.median(v) for v in vals]
            for x, v in zip(xs, vals):
                ax.plot([x, x], [min(v), max(v)], color=t[key], lw=2, alpha=0.4, solid_capstyle="round", zorder=2)
            ax.plot(xs, med, color=t[key], lw=2, marker="o", ms=8, mec=t["surface"], mew=1.5, zorder=3,
                    solid_joinstyle="round", solid_capstyle="round")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.05)
        ax.set_xlim(-0.25, len(THREADS) - 0.75)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([str(x) for x in THREADS])
        ax.locator_params(axis="y", nbins=4)
        if r == rows - 1:
            ax.set_xlabel("rayon threads", color=t["ink2"], fontsize=9.5, labelpad=6)
    return fig


def chart_stages(d, order, theme):
    t = THEMES[theme]
    threads = sorted({k[0] for k in d})
    W, ph, gy, left, right, top, bottom = 1200, 230, 96, 60, 24, 150, 72
    H = top + bottom + len(threads) * ph + (len(threads) - 1) * gy
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=t["surface"])
    rounds = len(d[(threads[0], order[0], MAIN)])
    header(fig, t, "Each commit, added in order: time relative to main",
           f"Lower is better. Median of {rounds} rounds' ratios to that round's main, commit order rotated.\n{MACHINE}.", W, H)
    lx = 24
    for color, label in zip(t["ramp"], STAGE_LABELS):
        fig.patches.append(plt.Rectangle((lx / W, 1 - 100 / H), 12 / W, 12 / H, transform=fig.transFigure, facecolor=color, edgecolor="none"))
        txt = fig.text((lx + 18) / W, 1 - 94 / H, label, color=t["ink2"], fontsize=10.5, va="center")
        fig.canvas.draw()
        lx += 18 + txt.get_window_extent().width + 22
    n = len(order)
    pxx = (W - left - right) / n
    bar, gap = 16, 2
    for k, th in enumerate(threads):
        y0 = bottom + (len(threads) - 1 - k) * (ph + gy)
        ax = fig.add_axes([left / W, y0 / H, (W - left - right) / W, ph / H])
        style(ax, t)
        ax.yaxis.grid(True, color=t["grid"], lw=1)
        ax.set_title(f"{th} threads", loc="left", color=t["ink"], fontsize=11, fontweight="bold", pad=10)
        group = len(STAGES) * bar + (len(STAGES) - 1) * gap
        top_v = 1.0
        for i, w in enumerate(order):
            for j, s in enumerate(STAGES):
                v = 1 / compare(d, th, w, s)[0]
                top_v = max(top_v, v)
                x0 = i - group / 2 / pxx + j * (bar + gap) / pxx
                ax.bar(x0, v, width=bar / pxx, align="edge", color=t["ramp"][j], lw=0, zorder=2)
        ax.set_ylim(0, top_v * 1.06)
        ax.set_yticks([x for x in (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5) if x <= top_v * 1.06])
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_xticks(range(n))
        labels = [pretty(w).replace(" · ", "\n").replace(", with_min_len(100)", "\nmin_len 100") for w in order]
        ax.set_xticklabels(labels, color=t["ink"], fontsize=9.5)
        ax.tick_params(axis="x", pad=7)
    return fig


def write_results(d, order, name, revs):
    with open(HERE / name, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["threads", "workload", "rev", "main_ms", "rev_ms", "speedup", "min", "max", "rounds_faster", "rounds"])
        for th in sorted({k[0] for k in d}):
            for w in order:
                for rev in revs:
                    s, lo, hi, faster, n = compare(d, th, w, rev)
                    out.writerow([th, w, rev, f"{st.median(d[(th, w, MAIN)].values()):.4f}",
                                  f"{st.median(d[(th, w, rev)].values()):.4f}", f"{s:.3f}", f"{lo:.3f}", f"{hi:.3f}", faster, n])


def main():
    plt.rcParams["font.family"] = FONT
    d, order = load("sweep.txt")
    write_results(d, order, "results.csv", [PR])
    stages = None
    if (HERE / "data" / "stages.txt").exists():
        stages, sorder = load("stages.txt")
        write_results(stages, sorder, "stages.csv", STAGES[1:])
    for theme in THEMES:
        figs = [("speedup", chart_speedup(d, order, theme)), ("scaling", chart_scaling(d, theme))]
        if stages:
            figs.append(("stages", chart_stages(stages, sorder, theme)))
        for name, fig in figs:
            path = HERE / f"{name}-{theme}.png"
            fig.savefig(path, dpi=DPI * 2, facecolor=THEMES[theme]["surface"])
            plt.close(fig)
            print(path)


if __name__ == "__main__":
    main()
