#!/usr/bin/env python3
"""Figures for the J-space mechanism results.  Run from the repo root:

    python src/figs/jspace_plots.py

Four figures, each answering one question:

  jspace_trajectory  where in the stack the value appears, and what happens to
                     it by the answer position
  jspace_control     does the evidence-position signal need the RIGHT event
  jspace_forest      both effects, all five models, with intervals
  jspace_slice       layer x condition, the closest analogue of the
                     global-workspace "slice" given that we read two positions

PALETTE.  Okabe-Ito, the same four hues the behavioural figures already use.
Validated: light mode passes lightness band, chroma floor, CVD separation
(worst adjacent dE 11.0 deutan), normal-vision floor and contrast. The two
REFERENCE series (T0, and the mismatched-event control) are deliberately gray
and dashed rather than a fifth and sixth hue -- they are baselines, not
categories, and gray fails the chroma floor as a categorical slot.

SCALES.  Gemma is read on the word margin and Qwen on the letter margin; those
are different units, so they never share an axis. The forest plot facets by
readout instead. Layer is plotted as relative depth so models with 33 and 61
layers can be compared.
"""
import os
import re

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt

# Okabe-Ito vermillion (#D55E00) replaced by a warm crimson: the orange read
# as too hot across the paper's figures. Validated light-mode with the dataviz
# validator (lightness band, chroma floor, CVD separation, normal-vision floor
# dE 24.5, contrast) -- all pass.
BLUE, VERM, GREEN, PURP = "#0072B2", "#B4495A", "#009E73", "#8C5AA8"
INK, MUTED, GRID = "#1a1a1a", "#5a5a5a", "#dcdcdc"
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "grid.color": GRID, "grid.linewidth": 0.5, "figure.dpi": 200,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})

# condition -> (colour, linestyle, label). Fixed order, never cycled.
STYLE = {
    "T1_explicit":    (BLUE,  "-",  "T1 stated"),
    "T2_implicit":    (VERM,  "-",  "T2 inferred"),
    "T3_counterfact": (GREEN, "-",  "T3 no rival"),
    "T5_offballot":   (PURP,  "-",  "T5 off ballot"),
    "T0_no_evidence": (MUTED, "--", "T0 no event"),
    "T2_mismatch":    (MUTED, ":",  "mismatched event"),
}
ORDER = list(STYLE)

# Figure sets. Each writes with its own TAG so re-rendering one never
# overwrites another -- the neuronpedia J-lens figures and the camilablank
# R-lens figures are different measurements and must not collide on disk.
SETS = {
    # neuronpedia J-lens (Salesforce-wikitext). The original five.
    "npj": ("", [
        ("results/R3_google_gemma-3-4b-it_nolabel.csv", "Gemma-3-4b", "word"),
        ("results/R3_google_gemma-3-12b-it_nolabel.csv", "Gemma-3-12b", "word"),
        ("results/R3_google_gemma-3-27b-it_nolabel.csv", "Gemma-3-27b", "word"),
        ("results/R4_Qwen_Qwen3.5-4B_probe.csv", "Qwen3.5-4B", "letter"),
        ("results/R4_Qwen_Qwen2.5-7B-Instruct_probe.csv", "Qwen2.5-7B",
         "letter"),
    ]),
    # camilablank R-lens (pile-10k, RelP backward graph), incl. the paper's
    # PRIMARY model, which has no instruct lens on neuronpedia at all.
    "cbr": ("_cbr", [
        ("results/LR_Qwen_Qwen3.5-9B_cb-r.csv", "Qwen3.5-9B", "letter"),
        ("results/LR_Qwen_Qwen3.5-4B_cb-r.csv", "Qwen3.5-4B", "letter"),
    ]),
}
TAG = ""
BASE_RE = re.compile(r"_T\d[_a-z]*_t\d+_p\d+_v\d+(__mismatch)?$")
os.makedirs("figures", exist_ok=True)


def load(path, readout):
    d = pd.read_csv(path, low_memory=False)
    d["base"] = d.id.map(lambda i: BASE_RE.sub("", str(i)))
    d["nlay"] = int(d.layer.max()) + 1
    d["depth"] = d.layer / (d.nlay - 1)
    # the answer position is read on whichever token pair the model uses;
    # the evidence position is ALWAYS the word margin (letters are zero there)
    d["m_ans"] = d.margin_letter if readout == "letter" else d.margin
    d["m_ev"] = d.margin
    return d


def ci(vals, n=2000):
    b = np.array([np.mean(np.random.choice(vals, len(vals), replace=True))
                  for _ in range(n)])
    return np.percentile(b, [2.5, 97.5])


def tidy(ax, zero=True):
    ax.yaxis.grid(True, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    if zero:
        ax.axhline(0, color=MUTED, lw=0.7, zorder=1)


# ------------------------------------------------------------------ fig 1
def fig_trajectory(d, name, readout):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for ax, pos, col, title in [
            (axes[0], "evidence", "m_ev",
             "at the event token\n(word readout)"),
            (axes[1], "answer", "m_ans",
             f"at the answer token\n({readout} readout)")]:
        s = d[d.position == pos]
        for c in ORDER:
            g = s[s.condition == c]
            if g.empty:
                continue
            colr, ls, lab = STYLE[c]
            y = g.groupby("depth")[col].mean()
            ax.plot(y.index, y.values, color=colr, ls=ls, lw=2.0,
                    label=lab, zorder=4 if c == "T2_implicit" else 3,
                    solid_capstyle="round")
        tidy(ax)
        ax.set_title(title, pad=4)
        ax.set_xlabel("relative depth in the stack")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("logprob(correct) $-$ logprob(distractor)")
    axes[1].legend(frameon=False, loc="lower left", ncol=2,
                   handlelength=1.6, columnspacing=1.0)
    fig.suptitle(f"{name}: the event-implied value is built, then loses the "
                 f"ballot", y=1.04, fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(f"figures/jspace_trajectory_{name}{TAG}.{ext}")
    plt.close(fig)
    print(f"wrote figures/jspace_trajectory_{name}{TAG}.pdf")


# ------------------------------------------------------------------ fig 2
def fig_control(pairs):
    fig, axes = plt.subplots(1, len(pairs), figsize=(2.1 * len(pairs), 2.3),
                             sharey=False)
    if len(pairs) == 1:
        axes = [axes]
    for ax, (d, name, _) in zip(axes, pairs):
        s = d[d.position == "evidence"]
        for c, colr, ls, lab in [("T2_implicit", VERM, "-", "real event"),
                                 ("T2_mismatch", MUTED, ":",
                                  "mismatched event")]:
            g = s[s.condition == c]
            mu = g.groupby("depth").m_ev.mean()
            lo = g.groupby("depth").m_ev.quantile(0.25)
            hi = g.groupby("depth").m_ev.quantile(0.75)
            ax.fill_between(mu.index, lo.values, hi.values, color=colr,
                            alpha=0.12, lw=0, zorder=2)
            ax.plot(mu.index, mu.values, color=colr, ls=ls, lw=2.0, zorder=4,
                    label=lab, solid_capstyle="round")
        tidy(ax)
        ax.set_title(name, pad=4)
        ax.set_xlabel("relative depth")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("logprob(correct) $-$ logprob(distractor)")
    axes[-1].legend(frameon=False, loc="upper left", handlelength=1.6)
    fig.suptitle("The signal at the event token requires the RIGHT event "
                 "(band = interquartile range over items)", y=1.06, fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(f"figures/jspace_control{TAG}.{ext}")
    plt.close(fig)
    print(f"wrote figures/jspace_control{TAG}.pdf")


# ------------------------------------------------------------------ fig 3
def fig_forest(rows):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for ax, ro, title in [(axes[0], "word", "Gemma  (word margin)"),
                          (axes[1], "letter", "Qwen  (letter margin)")]:
        sub = [r for r in rows if r["readout"] == ro]
        ys, labs = [], []
        for i, r in enumerate(sub):
            for k, (key, colr, off) in enumerate(
                    [("deriv", VERM, +0.16), ("ballot", PURP, -0.16)]):
                m, lo, hi = r[key]
                y = len(sub) - 1 - i + off
                ax.plot([lo, hi], [y, y], color=colr, lw=2.0,
                        solid_capstyle="round", zorder=3)
                ax.plot([m], [y], "o", ms=8, color=colr, mec="white", mew=1.2,
                        zorder=4)
            ys.append(len(sub) - 1 - i)
            labs.append(r["name"])
        ax.axvline(0, color=MUTED, lw=0.7, zorder=1)
        ax.set_yticks(ys)
        ax.set_yticklabels(labs)
        ax.set_ylim(-0.6, len(sub) - 0.4)
        ax.set_xlabel("paired effect (margin units)")
        ax.set_title(title, pad=4)
        ax.xaxis.grid(True, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    # direct labels instead of a legend box: two series only
    axes[0].text(0.62, 0.12, "derivation", color=VERM,
                 transform=axes[0].transAxes, fontsize=7.5, fontweight="bold")
    axes[0].text(0.62, 0.02, "ballot", color=PURP,
                 transform=axes[0].transAxes, fontsize=7.5, fontweight="bold")
    fig.suptitle("Both effects, every model, with 95% bootstrap intervals",
                 y=1.05, fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(f"figures/jspace_forest{TAG}.{ext}")
    plt.close(fig)
    print(f"wrote figures/jspace_forest{TAG}.pdf")


# ------------------------------------------------------------------ fig 4
def fig_slice(d, name):
    """layer x condition, signed margin -> diverging map, gray midpoint."""
    conds = [c for c in ORDER if c in set(d.condition)]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6),
                             constrained_layout=True)
    for ax, pos, col, title in [(axes[0], "evidence", "m_ev", "event token"),
                                (axes[1], "answer", "m_ans", "answer token")]:
        s = d[d.position == pos]
        M = np.vstack([s[s.condition == c].groupby("layer")[col].mean().values
                       for c in conds])
        v = np.nanpercentile(np.abs(M), 98)
        im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v,
                       interpolation="nearest")
        ax.set_yticks(range(len(conds)))
        # label the rows ONCE: the right panel's labels collided with the
        # left panel's colourbar
        ax.set_yticklabels([STYLE[c][2] for c in conds] if pos == "evidence"
                           else [])
        ax.set_xlabel("layer")
        ax.set_title(title, pad=4)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=axes, pad=0.02, fraction=0.030)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5, length=0)
    cb.set_label("logprob(correct) $-$ logprob(distractor)", fontsize=6.5)
    fig.suptitle(f"{name}: red = disposed toward the event-implied option, "
                 f"blue = toward the distractor", y=1.05, fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(f"figures/jspace_slice_{name}{TAG}.{ext}")
    plt.close(fig)
    print(f"wrote figures/jspace_slice_{name}{TAG}.pdf")


def _effect_by_depth(path, lo_q=2.5, hi_q=97.5, nboot=1500):
    """Per-depth paired effect (T2 minus its own mismatched twin) with a
    bootstrap interval over items. This is the quantity the tests use, so it
    is the quantity to plot when comparing two lenses."""
    d = load(path, "letter")
    ev = d[d.position == "evidence"]
    t2 = (ev[ev.condition == "T2_implicit"]
          .groupby(["base", "depth"]).m_ev.mean())
    mm = (ev[ev.condition == "T2_mismatch"]
          .groupby(["base", "depth"]).m_ev.mean())
    j = pd.concat([t2, mm], axis=1, keys=["a", "b"]).dropna()
    eff = (j.a - j.b).unstack("depth")            # items x depth
    X = eff.values
    mu = np.nanmean(X, axis=0)
    idx = np.random.randint(0, X.shape[0], (nboot, X.shape[0]))
    bs = np.nanmean(X[idx], axis=1)
    lo, hi = np.percentile(bs, [lo_q, hi_q], axis=0)
    return np.array(eff.columns, dtype=float), mu, lo, hi


def fig_jr(models):
    """J-lens vs R-lens, ON THE SAME AXES, as the paired effect by depth.

    Both lenses run on the same forward pass and the same items -- only the
    backward graph differs -- so the two curves are directly comparable and
    any gap between them is attributable to the estimator alone.
    """
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 2.6))
    if len(models) == 1:
        axes = [axes]
    for ax, name in zip(axes, models):
        for lens, colr, lab in [("cb-j", BLUE, "J-lens"),
                                ("cb-r", VERM, "R-lens")]:
            path = f"results/LR_Qwen_{name}_{lens}.csv"
            if not os.path.exists(path):
                continue
            x, mu, lo, hi = _effect_by_depth(path)
            o = np.argsort(x)
            ax.fill_between(x[o], lo[o], hi[o], color=colr, alpha=0.15, lw=0,
                            zorder=2)
            ax.plot(x[o], mu[o], color=colr, lw=2.0, label=lab, zorder=4,
                    solid_capstyle="round")
        ax.axvspan(0, 0.22, color=MUTED, alpha=0.07, lw=0, zorder=0)
        tidy(ax)
        ax.set_title(name, pad=4)
        ax.set_xlabel("relative depth in the stack")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("inference-specific effect\n"
                       "(T2 $-$ mismatched event)")
    axes[0].text(0.11, 0.03, "early band", transform=axes[0].transAxes,
                 fontsize=6.5, color=MUTED, ha="center")
    axes[-1].legend(frameon=False, loc="upper left", handlelength=1.6)
    fig.suptitle("Same items, same forward pass, only the backward graph "
                 "differs (band = 95% bootstrap over items)",
                 y=1.05, fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(f"figures/jspace_JvsR_effect.{ext}")
    plt.close(fig)
    print("wrote figures/jspace_JvsR_effect.pdf")


def main(setname="npj"):
    global TAG
    TAG, files = SETS[setname]
    loaded, rows = [], []
    for path, name, ro in files:
        if not os.path.exists(path):
            print(f"  (missing {path})")
            continue
        d = load(path, ro)
        loaded.append((d, name, ro))
        nl = int(d.nlay.iloc[0])

        ev = d[d.position == "evidence"]
        lo, hi = int(0.42 * nl), int(0.74 * nl)
        a = ev[(ev.condition == "T2_implicit") & ev.layer.between(lo, hi)] \
            .groupby("base").m_ev.mean()
        b = ev[(ev.condition == "T2_mismatch") & ev.layer.between(lo, hi)] \
            .groupby("base").m_ev.mean()
        j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
        dv = (j.a - j.b).values

        mass = d.letter_mass if ro == "letter" else d.word_mass
        an = d[(d.position == "answer") & (mass >= 0.10)]
        alo = int(0.62 * nl)
        x = an[(an.condition == "T5_offballot") & an.layer.between(alo, nl - 1)] \
            .groupby("base").m_ans.mean()
        y = an[(an.condition == "T2_implicit") & an.layer.between(alo, nl - 1)] \
            .groupby("base").m_ans.mean()
        k = pd.concat([x, y], axis=1, keys=["a", "b"]).dropna()
        bl = (k.a - k.b).values

        rows.append(dict(name=name, readout=ro,
                         deriv=(dv.mean(), *ci(dv)),
                         ballot=(bl.mean(), *ci(bl))))
        fig_trajectory(d, name, ro)
        fig_slice(d, name)

    if loaded:
        pool = [x for x in loaded if x[2] == "word"] or loaded
        fig_control(pool[:3])
    if rows:
        fig_forest(rows)
    if setname == "cbr":
        have = [m for m in ["Qwen3.5-9B", "Qwen3.5-4B"]
                if os.path.exists(f"results/LR_Qwen_{m}_cb-j.csv")
                and os.path.exists(f"results/LR_Qwen_{m}_cb-r.csv")]
        if have:
            fig_jr(have)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "npj")
