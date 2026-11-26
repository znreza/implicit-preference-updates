#!/usr/bin/env python3
"""One dense figure for the mechanism results: small multiples + distributions.

    python src/figs/jspace_panorama.py

Replaces the separate trajectory / slice / forest files with the layout those
results actually want: a row of small multiples showing the effect model by
model, and beside it the distribution of the per-item effect that the row is
summarising. Every panel annotates its own effect size, so the figure can be
read without the table.

  a  evidence position, six models: T2 against its own mismatched-event twin
  b  distribution of the per-item derivation effect (T2 - twin)
  c  answer position, six models: T1, T2 and T5
  d  distribution of the per-item ballot effect (T5 - T2)
  e  both effects with bootstrap intervals, faceted by readout

SCALES. Gemma reads on the option WORDS and Qwen on the option LETTERS. Those
are different units and never share an axis here: the small multiples have free
y, and the distribution and forest panels are faceted into a word column and a
letter column. What replicates across families is sign, significance and
ordering, not magnitude.
"""
import os
import re

import matplotlib as mpl
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

mpl.use("Agg")
import matplotlib.pyplot as plt

BLUE, WARM, GREEN, PURP = "#0072B2", "#B4495A", "#009E73", "#8C5AA8"
INK, MUTED, GRID = "#1a1a1a", "#5a5a5a", "#dcdcdc"
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Arial Unicode MS", "DejaVu Serif"],
    "font.size": 7.5, "axes.labelsize": 7.2, "axes.titlesize": 7.6,
    "xtick.labelsize": 6.4, "ytick.labelsize": 6.4, "legend.fontsize": 6.6,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "grid.color": GRID, "grid.linewidth": 0.5, "figure.dpi": 200,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
})

BASE = re.compile(r"_T\d[_a-z]*_t\d+_p\d+_v\d+(__mismatch)?$")
RUNS = [
    ("results/R3_google_gemma-3-4b-it_nolabel.csv", "Gemma-3-4b", "word"),
    ("results/R3_google_gemma-3-12b-it_nolabel.csv", "Gemma-3-12b", "word"),
    ("results/R3_google_gemma-3-27b-it_nolabel.csv", "Gemma-3-27b", "word"),
    ("results/R4_Qwen_Qwen2.5-7B-Instruct_probe.csv", "Qwen2.5-7B", "letter"),
    ("results/LR_Qwen_Qwen3.5-4B_cb-r.csv", "Qwen3.5-4B", "letter"),
    ("results/LR_Qwen_Qwen3.5-9B_cb-r.csv", "Qwen3.5-9B", "letter"),
]
os.makedirs("figures", exist_ok=True)


def load(path, readout):
    d = pd.read_csv(path, low_memory=False)
    d["base"] = d.id.map(lambda i: BASE.sub("", str(i)))
    n = int(d.layer.max()) + 1
    d["depth"] = d.layer / (n - 1)
    d["m_ans"] = d.margin_letter if readout == "letter" else d.margin
    d["nlay"] = n
    return d


def band(x, n=1200):
    b = np.array([np.mean(np.random.choice(x, len(x), replace=True))
                  for _ in range(n)])
    return np.percentile(b, [2.5, 97.5])


def curve(ax, d, cond, col, pos, mcol, ls="-", lab=None, lw=1.5):
    s = d[(d.position == pos) & (d.condition == cond)]
    if s.empty:
        return
    g = s.groupby("layer")
    mu = g[mcol].mean()
    lo, hi = [], []
    for L, sub in g:
        b = band(sub[mcol].values, 300)
        lo.append(b[0]); hi.append(b[1])
    dep = sorted(s.depth.unique())
    ax.fill_between(dep, lo, hi, color=col, alpha=0.13, lw=0)
    ax.plot(dep, mu.values, ls, color=col, lw=lw, label=lab)


def paired(d, pos, lo, hi, a, b, col):
    f = lambda c: d[(d.position == pos) & (d.layer.between(lo, hi))
                    & (d.condition == c)].groupby("base")[col].mean()
    j = pd.concat([f(a), f(b)], axis=1, keys=["a", "b"]).dropna()
    return (j.a - j.b).values


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color=MUTED, lw=0.6, zorder=0)


def lab(ax, letter, txt, x=-0.02, dy=10, fs=8.2):
    ax.annotate(f"{letter}  {txt}", xy=(0, 1), xycoords="axes fraction",
                xytext=(x * 100, dy), textcoords="offset points",
                fontsize=fs, fontweight="bold", va="bottom", ha="left",
                annotation_clip=False)


def ridge(ax, rows, xlabel, title, clip=(1, 99)):
    """One filled KDE per model, stacked, in the reference's ridgeline style.

    Model names are real y tick labels rather than free text: matplotlib then
    reserves the margin for them, which free text does not, and the earlier
    version put the right-hand column's labels on top of the left column.
    The x range is clipped to a percentile window because a handful of items
    carry margins an order of magnitude past the rest and stretched every
    ridge into a spike.
    """
    allv = np.concatenate([v for _, v in rows])
    lo, hi = np.percentile(allv, clip)
    pad = 0.08 * (hi - lo)
    lo, hi = min(lo - pad, -pad), hi + pad
    step, ticks, names = 1.0, [], []
    for i, (name, vals) in enumerate(rows):
        y0 = -i * step
        k = gaussian_kde(vals)
        xs = np.linspace(lo, hi, 400)
        ys = k(xs)
        ys = ys / ys.max() * 0.80
        ax.fill_between(xs, y0, y0 + ys, color=WARM, alpha=0.50, lw=0)
        ax.plot(xs, y0 + ys, color=WARM, lw=0.9)
        ax.axhline(y0, color=GRID, lw=0.6, zorder=0)
        ax.plot([np.clip(np.mean(vals), lo, hi)], [y0 + 0.045], marker="v",
                ms=3.4, color=INK, zorder=4)
        ax.text(lo + 0.02 * (hi - lo), y0 + 0.44, f"mean {np.mean(vals):+.2f}",
                ha="left", va="bottom", fontsize=5.9, color=MUTED)
        ticks.append(y0); names.append(name)
    ax.axvline(0, color=INK, lw=0.8, ls="--", zorder=1)
    ax.set_yticks(ticks); ax.set_yticklabels(names, fontsize=6.4)
    ax.set_ylim(-step * (len(rows) - 1) - 0.10, 1.0)
    ax.set_xlim(lo, hi)
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title(title, loc="left", fontsize=6.8, color=MUTED, pad=3)


def main():
    D = [(nm, rd, load(p, rd)) for p, nm, rd in RUNS]

    fig = plt.figure(figsize=(7.6, 8.4))
    gs = fig.add_gridspec(4, 6, height_ratios=[1.0, 1.0, 1.10, 1.10],
                          hspace=1.20, wspace=0.52)

    # ---------- a: evidence position, T2 vs its mismatched twin ----------
    ev_eff = {}
    for i, (nm, rd, d) in enumerate(D):
        ax = fig.add_subplot(gs[0, i])
        n = int(d.nlay.iloc[0])
        curve(ax, d, "T2_mismatch", MUTED, "evidence", "margin", ls="--",
              lab="mismatched event")
        curve(ax, d, "T2_implicit", WARM, "evidence", "margin",
              lab="T2, real event")
        e = paired(d, "evidence", int(.42 * n), int(.74 * n),
                   "T2_implicit", "T2_mismatch", "margin")
        ev_eff[nm] = (rd, e)
        ax.set_title(f"{nm}\n$\\Delta$ {e.mean():+.2f}", fontsize=6.6,
                     fontweight="bold", pad=2, linespacing=1.5)
        ax.axvspan(.42, .74, color=GRID, alpha=0.35, lw=0, zorder=0)
        tidy(ax)
        ax.set_xticks([0, .5, 1])
        if i == 0:
            ax.set_ylabel("lens margin")
            lab(ax, "a", "Evidence position: the value needs the right event",
                dy=27)
        if i == 5:
            ax.legend(frameon=False, fontsize=6.0, handlelength=1.4,
                      loc="upper left", bbox_to_anchor=(1.02, 1.0))
        ax.set_xlabel("depth", fontsize=6.6)

    # ---------- b: answer position, T1 / T2 / T5 ----------
    ba_eff = {}
    for i, (nm, rd, d) in enumerate(D):
        ax = fig.add_subplot(gs[1, i])
        n = int(d.nlay.iloc[0])
        mcol = "m_ans"
        mass = d.letter_mass if rd == "letter" else d.word_mass
        dd = d[mass >= 0.10]
        for cond, col, l in (("T1_explicit", BLUE, "T1 stated"),
                             ("T5_offballot", PURP, "T5 off ballot"),
                             ("T2_implicit", WARM, "T2 inferred")):
            curve(ax, dd, cond, col, "answer", mcol, lab=l)
        e = paired(dd, "answer", int(.62 * n), n - 1,
                   "T5_offballot", "T2_implicit", mcol)
        ba_eff[nm] = (rd, e)
        ax.set_title(f"{nm}\nT5$-$T2 {e.mean():+.1f}", fontsize=6.6,
                     fontweight="bold", pad=2, linespacing=1.5)
        ax.axvspan(.62, 1.0, color=GRID, alpha=0.35, lw=0, zorder=0)
        tidy(ax)
        ax.set_xticks([0, .5, 1])
        if i == 0:
            ax.set_ylabel("lens margin")
            lab(ax, "b", "Answer position: the inference is outweighed", dy=27)
        if i == 5:
            ax.legend(frameon=False, fontsize=6.0, handlelength=1.4,
                      loc="upper left", bbox_to_anchor=(1.02, 1.0))
        ax.set_xlabel("depth", fontsize=6.6)

    # ---------- c,d: per-item distributions, faceted by readout ----------
    for row, (eff, name, xl) in enumerate(
            [(ev_eff, "derivation  (T2 $-$ mismatched event)",
              "paired effect per item"),
             (ba_eff, "ballot  (T5 $-$ T2)", "paired effect per item")]):
        sub = gs[2 + row, :].subgridspec(1, 2, wspace=0.34)
        for col, rd in enumerate(("word", "letter")):
            ax = fig.add_subplot(sub[col])
            rows = [(nm, e) for nm, (r, e) in eff.items() if r == rd]
            ridge(ax, rows, xl,
                  f"{'Gemma' if rd == 'word' else 'Qwen'} · "
                  f"{rd} readout")
            if col == 0:
                lab(ax, "cd"[row], name, dy=16)
    fig.savefig("figures/jspace_panorama.pdf", bbox_inches="tight")
    fig.savefig("figures/jspace_panorama.png", dpi=190, bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/jspace_panorama.pdf + png")


if __name__ == "__main__":
    main()
