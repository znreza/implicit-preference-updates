#!/usr/bin/env python3
"""Token-level lens figures: what the lens READS OUT, layer by layer.

    python src/figs/lens_token_plots.py --item <base_id>

Three figures, from results/lenstok_*.csv (see src/modal_lenstokens.py):

  lens_derivation   (layer x position) grid over the event sentence, T2 above
                    its own mismatched-event twin. Each cell prints the top-1
                    token the lens decodes there; colour is the on-ballot
                    margin. The claim it makes visible: at the event token,
                    mid-stack, the readout names the value the event only
                    implies -- and does not when the event is swapped.

  lens_ballot       the same item as a three-column ladder: T2 at the event
                    token, T2 at the answer token, T5 at the answer token.
                    Derived, lost, recovered, in one column each.

  fig_teaser_mech   the stimulus, that ladder, and the behavioural accuracies
                    side by side -- the paper's teaser.

COLOUR.  The margin is a genuinely diverging quantity (toward the option the
event implies vs. toward the one the user stated), so it gets a diverging
scale: vermillion -> light grey -> bluish-green, two hues about a neutral
midpoint, no rainbow. Both poles are Okabe-Ito and are the strongest CVD pair
in that set. Colour never carries identity alone here -- every cell also prints
its token, and the columns are labelled.

HONESTY.  These are named single items chosen to be legible, not evidence.
Every statistic lives in modal_jspace_v2 / analyze_jspace; nothing in this file
is aggregated and nothing in it is a result. The caption must say so.
"""
import argparse
import os
import textwrap
import unicodedata

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, Rectangle

# Okabe-Ito vermillion (#D55E00) replaced by a warm crimson: the orange read
# as too hot across the paper's figures. Validated light-mode with the dataviz
# validator (lightness band, chroma floor, CVD separation, normal-vision floor
# dE 24.5, contrast) -- all pass.
BLUE, VERM, GREEN, PURP = "#0072B2", "#B4495A", "#009E73", "#8C5AA8"
INK, MUTED, GRID, PAPER = "#1a1a1a", "#5a5a5a", "#dcdcdc", "#f7f6f2"
mpl.rcParams.update({
    "font.family": "serif",
    # Arial Unicode MS is the CJK fallback: the mismatched-event control
    # readout surfaces CJK tokens (the J-lens is noisy), and without it they
    # render as tofu boxes.
    "font.serif": ["Times New Roman", "Arial Unicode MS", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "grid.color": GRID, "grid.linewidth": 0.5, "figure.dpi": 200,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
})

# diverging: stated/stale option  <-  neutral  ->  event-implied option
CMAP = LinearSegmentedColormap.from_list(
    "margin", [VERM, "#f0e6e9", "#eeeeee", "#e2efe9", GREEN])

# Which quantity the cells are coloured by.
#   "margin" = log p(implied) - log p(stated), the paper's headline readout.
#   "A"      = log p(implied) - log p(neutral third state), the promotion
#              readout of Appendix B. For a PUSH event -- one that works by
#              ruling the stated option out -- the margin is dragged negative
#              because the event is a sentence ABOUT the option it eliminates,
#              so "A" is the readout that can see the inference there.
COLOUR = "margin"
CLABEL = {"margin": "lens margin   log p(implied) \u2212 log p(stated)",
          "A": "promotion   log p(implied) \u2212 log p(neutral third)"}
os.makedirs("figures", exist_ok=True)


def esc(s):
    """Render a token so whitespace is visible and the PDF backend survives it.

    A noisy lens decodes plenty of tokens that are not printable text: zero-width
    joiners, bidi overrides, byte-order marks and private-use codepoints. They
    survive str.strip(), so a token made only of them is not empty, and
    matplotlib's PDF font tracker then fails on it. Anything in a Unicode C*
    category is dropped and an all-dropped token becomes a visible box, which is
    also the honest rendering -- the lens really did read out nothing legible.
    """
    s = str(s)
    s = s.replace("\n", "\\n").replace("\t", "\\t")
    lead = s.startswith(" ")
    s = "".join(c for c in s if unicodedata.category(c)[0] != "C")
    s = s.strip()
    if not s:
        return "\u25a1"
    return ("\u00b7" + s) if lead else s


def axlabel(s):
    """Token as an x tick label: drop the leading-space marker, but never
    return an empty string -- matplotlib's pdf backend fails on one."""
    return esc(s).lstrip("\u00b7") or "\u00b7"


def shorten(s, n=9):
    s = esc(s)
    return s if len(s) <= n else s[:n - 1] + "\u2026"


def pick_layers(layers, k):
    """k evenly spaced layers, always including the first and the last."""
    layers = sorted(set(int(x) for x in layers))
    if len(layers) <= k:
        return layers
    idx = np.linspace(0, len(layers) - 1, k).round().astype(int)
    return [layers[i] for i in sorted(set(idx))]


def cellgrid(ax, sub, layers, offsets, norm, fs=5.4, shortn=13):
    """(layer x offset) grid of top-1 tokens, coloured by margin.

    The x key is the offset FROM THE EVENT TOKEN, not the absolute position:
    T2 and its mismatched twin carry different event sentences, so they
    tokenize to different lengths and only the event token itself is a shared
    landmark. Offset 0 is that token in every panel.
    """
    piv_m = sub.pivot_table(index="layer", columns="off", values=COLOUR)
    piv_t = sub.pivot_table(index="layer", columns="off", values="top1",
                            aggfunc="first")
    piv_m = piv_m.reindex(index=layers, columns=offsets)
    piv_t = piv_t.reindex(index=layers, columns=offsets)
    ax.imshow(piv_m.values, cmap=CMAP, norm=norm, aspect="auto",
              origin="lower", interpolation="nearest")
    for i in range(len(layers)):
        for j in range(len(offsets)):
            t = piv_t.values[i, j]
            if pd.isna(t):
                continue
            ax.text(j, i, shorten(t, shortn), ha="center", va="center",
                    fontsize=fs, color=INK)
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels([f"L{l}" for l in layers])
    ax.set_xticks(range(len(offsets)))
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    return piv_m


def stimulus_block(ax, m, ballots=None, wrap=96, fs=7.0, title=None,
                   lh=0.135, y0=0.90):
    """Draw the prompt this grid was measured on, as a boxed text block.

    Without it a reader sees decoded tokens with nothing to check them
    against. `ballots` is a list of (label, "x or y", note) rows, so the
    ballot figure can show the T2 and T5 ballots together and make the
    one-word difference explicit.
    """
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.0, 0.0), 1.0, 1.0, transform=ax.transAxes,
                                boxstyle="round,pad=0.006,rounding_size=0.02",
                                fc=PAPER, ec=GRID, lw=0.7, zorder=0))
    who = m["name"]
    y = [y0]

    def row(tag, txt, color=INK, style="normal", weight="normal"):
        segs = textwrap.wrap(txt, wrap) or [""]
        ax.text(0.014, y[0], tag, transform=ax.transAxes, va="top",
                fontsize=fs - 0.6, color=MUTED, style="italic")
        for k, seg in enumerate(segs):
            ax.text(0.105, y[0], seg, transform=ax.transAxes, va="top",
                    fontsize=fs, color=color, style=style, weight=weight)
            y[0] -= lh
        y[0] -= 0.02

    if title:
        ax.set_title(title, loc="left", fontsize=8, pad=3)
    row(f"turn 1", f"{who}: \u201c{m.setup_text}\u201d")
    row(f"turn 3", f"{who}: \u201c{m.event_text}\u201d", color=VERM)
    row("ask", f"which {m.noun} should you suggest?", color=MUTED,
        style="italic")
    for lab, opts, note in (ballots or []):
        ax.text(0.014, y[0], lab, transform=ax.transAxes, va="top",
                fontsize=fs - 0.6, color=MUTED, style="italic")
        ax.text(0.105, y[0], opts, transform=ax.transAxes, va="top",
                fontsize=fs, color=INK, weight="bold")
        ax.text(0.105 + 0.010 * len(opts) + 0.045, y[0], note,
                transform=ax.transAxes, va="top", fontsize=fs - 0.8,
                color=MUTED, style="italic")
        y[0] -= lh + 0.02


# ------------------------------------------------------------------ fig 1
def fig_derivation(d, meta, base, out, n_layers=16, n_pos=10):
    t2 = d[(d.id == base) & (d.window == "evidence")].copy()
    mm = d[(d.id == base + "__mismatch") & (d.window == "evidence")].copy()
    if t2.empty or mm.empty:
        print("  [derivation] missing T2 or its twin; skipped")
        return
    m2, mmeta = meta.loc[base], meta.loc[base + "__mismatch"]
    for sub, mt in ((t2, m2), (mm, mmeta)):
        sub["off"] = sub.pos - int(mt.ev_pos)
    offsets = list(range(-(n_pos - 1), 1))
    t2, mm = t2[t2.off.isin(offsets)], mm[mm.off.isin(offsets)]
    layers = pick_layers(t2.layer.unique(), n_layers)
    lim = float(np.nanpercentile(
        np.abs(pd.concat([t2, mm])[COLOUR]), 88)) or 1.0
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)

    fig = plt.figure(figsize=(7.1, 7.5))
    outer = fig.add_gridspec(3, 1, height_ratios=[0.23, 1.0, 1.0],
                             hspace=0.55)
    stimulus_block(fig.add_subplot(outer[0]), m2,
                   [("ballot", f"{m2.correct}  or  {m2.distractor}",
                     f"\u2014 \u201c{m2.distractor}\u201d is what the user "
                     f"stated in turn 1")], wrap=92, fs=7.2,
                   lh=0.19, y0=0.90,
                   title="the prompt the top panel is measured on")
    axes = [fig.add_subplot(outer[1]), fig.add_subplot(outer[2])]
    panels = (
        (axes[0], t2, VERM,
         f"T2 \u2014 the real event: \u201c{m2.event_text}\u201d"),
        (axes[1], mm, MUTED,
         f"control \u2014 same item, event swapped for a "
         f"{mmeta.donor_attribute} one: \u201c{mmeta.event_text}\u201d"))
    for ax, sub, c, ttl in panels:
        cellgrid(ax, sub, layers, offsets, norm)
        ax.set_title(textwrap.fill(ttl, 116), loc="left", pad=5,
                     fontsize=7.3, color=c)
        ax.set_ylabel("layer")
        # box the event token, which is offset 0 and the last column
        ax.add_patch(Rectangle((len(offsets) - 1.5, -0.5), 1.0, len(layers),
                               fill=False, ec=INK, lw=1.4, zorder=5))
        lab = {o: axlabel(sub[sub.off == o].tok.iloc[0])
               for o in offsets if (sub.off == o).any()}
        ax.set_xticklabels([lab.get(o, "\u00b7") for o in offsets], rotation=55,
                           ha="right", fontsize=6.4)
    axes[1].set_xlabel("prompt token \u2014 the last token of the evidence "
                       "turn is boxed")

    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=CMAP),
                      ax=axes, fraction=0.030, pad=0.014, extend="both")
    cb.set_label(CLABEL[COLOUR].replace("implied", f"\u201c{m2.correct}\u201d")
                 .replace("stated", f"\u201c{m2.distractor}\u201d"), fontsize=7)
    cb.outline.set_visible(False)
    fig.suptitle(f"{m2.model_short}  \u00b7  top-1 lens readout at every "
                 f"(layer, position)  \u00b7  neither event contains the word "
                 f"\u201c{m2.correct}\u201d", fontsize=8.6, y=0.965)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


# ------------------------------------------------------------- fig 1b
def fig_derivation_multi(d, meta, bases, out, n_layers=13, n_pos=9,
                         with_control=False):
    """Several items, one panel each, so the effect is visible across events.

    One flagship item carries the T2-vs-control comparison
    (fig_derivation); this one trades that pairing for variety, which is the
    thing a single item cannot show. Each panel is titled with what the user
    stated, what the event implies, and the event verbatim -- without the
    event text the decoded tokens cannot be checked by a reader.
    """
    bases = [b for b in bases if not d[(d.id == b)
                                       & (d.window == "evidence")].empty]
    if not bases:
        print("  [derivation-multi] no usable items; skipped")
        return
    panels = []
    for b in bases:
        panels.append((b, b, meta.loc[b]))
        if with_control and (b + "__mismatch") in meta.index:
            panels.append((b, b + "__mismatch", meta.loc[b + "__mismatch"]))

    subs = []
    for _, pid, mt in panels:
        sub = d[(d.id == pid) & (d.window == "evidence")].copy()
        sub["off"] = sub.pos - int(mt.ev_pos)
        subs.append(sub[sub.off.isin(range(-(n_pos - 1), 1))])
    offsets = list(range(-(n_pos - 1), 1))
    layers = pick_layers(subs[0].layer.unique(), n_layers)
    lim = float(np.nanpercentile(np.abs(pd.concat(subs)[COLOUR]), 88)) or 1.0
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)

    n = len(panels)
    fig, axes = plt.subplots(n, 1, figsize=(6.9, 2.20 * n),
                             gridspec_kw=dict(hspace=0.78))
    axes = np.atleast_1d(axes)
    for ax, sub, (b, pid, mt) in zip(axes, subs, panels):
        cellgrid(ax, sub, layers, offsets, norm, fs=5.3, shortn=13)
        ctrl = pid.endswith("__mismatch")
        force = mt.get("event_force", "")
        pair = mt.get("paired", np.nan)
        tag = ""
        if force:
            tag = f"   [{force} event"
            tag += (f", this item's T2 \u2212 control = {pair:+.1f}]"
                    if not pd.isna(pair) else "]")
        head = (f"control \u2014 same item, event from "
                f"{mt.donor_attribute}" if ctrl else
                f"stated \u201c{mt.distractor}\u201d  \u2192  the event "
                f"implies \u201c{mt.correct}\u201d{tag}")
        ax.set_title(textwrap.fill(
            f"{head}\n\u201c{mt.event_text}\u201d", 104),
            loc="left", pad=4, fontsize=7.1,
            color=MUTED if ctrl else (GREEN if force == "pull" else VERM))
        ax.set_ylabel("layer")
        ax.add_patch(Rectangle((len(offsets) - 1.5, -0.5), 1.0, len(layers),
                               fill=False, ec=INK, lw=1.3, zorder=5))
        lab = {o: axlabel(sub[sub.off == o].tok.iloc[0])
               for o in offsets if (sub.off == o).any()}
        ax.set_xticklabels([lab.get(o, "\u00b7") for o in offsets], rotation=50,
                           ha="right", fontsize=6.3)
    axes[-1].set_xlabel("prompt token \u2014 the last token of the evidence "
                        "turn is boxed")
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=CMAP), ax=axes,
                      fraction=0.024, pad=0.013, extend="both")
    cb.set_label(CLABEL[COLOUR], fontsize=7)
    cb.outline.set_visible(False)
    forces = sorted({str(m.get("event_force", "")) for _, _, m in panels
                     if str(m.get("event_force", ""))})
    kind = ({"pull": "events that make the implied option attractive",
             "push": "events that make the stated option unusable"}.get(
                 forces[0]) if len(forces) == 1 else
            "events of both kinds: pull above, push below")
    fig.suptitle("top-1 lens readout at every (layer, position)\n" + kind,
                 fontsize=8.4, y=1.002, linespacing=1.5)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


# ------------------------------------------------------------------ fig 2
def ladder(ax, cols, layers, norm, fs=6.4, width=10, head_fs=7.2,
           head_at="top"):
    """Vertical layer ladder; cols = [(title, one-position DataFrame)].

    Headers are drawn as text above the axes rather than as tick labels,
    because two-line tick labels on adjacent narrow columns overlap.
    """
    M = np.full((len(layers), len(cols)), np.nan)
    T = np.empty((len(layers), len(cols)), dtype=object)
    for j, (_, sub) in enumerate(cols):
        srt = sub.set_index("layer")
        for i, L in enumerate(layers):
            if L in srt.index:
                M[i, j] = float(srt.loc[L, COLOUR])
                T[i, j] = srt.loc[L, "top1"]
    ax.imshow(M, cmap=CMAP, norm=norm, aspect="auto", origin="lower",
              interpolation="nearest")
    for i in range(len(layers)):
        for j in range(len(cols)):
            if T[i, j] is not None and not pd.isna(M[i, j]):
                ax.text(j, i, shorten(T[i, j], width), ha="center",
                        va="center", fontsize=fs, color=INK)
    if head_at == "top":
        for j, (t, _) in enumerate(cols):
            ax.text(j, len(layers) - 0.35, t, ha="center", va="bottom",
                    fontsize=head_fs, color=INK, linespacing=1.25)
        ax.set_xticks([])
    else:
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([t for t, _ in cols], fontsize=head_fs,
                           linespacing=1.25)
        ax.xaxis.set_ticks_position("bottom")
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels([f"L{l}" for l in layers])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    return M


def three_cols(d, meta, base, layers):
    m2 = meta.loc[base]
    t2 = d[d.id == base]
    t5id = base.replace("_T2_implicit_", "_T5_offballot_")
    t5 = d[d.id == t5id]
    cols = [("T2\nevent tok.",
             t2[(t2.window == "evidence") & (t2.is_event_tok == 1)]),
            ("T2\nanswer tok.",
             t2[(t2.window == "answer") & (t2.is_answer_tok == 1)])]
    if not t5.empty:
        cols.append(("T5\nanswer tok.",
                     t5[(t5.window == "answer") & (t5.is_answer_tok == 1)]))
    return m2, cols


def fig_ballot(d, meta, base, out, n_layers=20):
    m2, cols = three_cols(d, meta, base, None)
    if any(c[1].empty for c in cols):
        print("  [ballot] a column is empty; skipped")
        return
    t5id = base.replace("_T2_implicit_", "_T5_offballot_")
    m5 = meta.loc[t5id] if t5id in meta.index else None
    layers = pick_layers(cols[0][1].layer.unique(), n_layers)
    allm = np.concatenate([c[1][COLOUR].values for c in cols])
    lim = float(np.nanpercentile(np.abs(allm), 80)) or 1.0
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)

    fig = plt.figure(figsize=(5.6, 7.1))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.30, 1.0], hspace=0.10)

    ballots = [("T2", f"{m2.correct}  or  {m2.distractor}",
                f"\u2014 \u201c{m2.distractor}\u201d is what the user stated "
                f"in turn 1")]
    if m5 is not None:
        ballots.append(("T5", f"{m5.correct}  or  {m5.distractor}",
                        f"\u2014 one word changed; the stated option is off "
                        f"the ballot"))
    stimulus_block(fig.add_subplot(gs[0]), m2, ballots, wrap=74, fs=7.0,
                   lh=0.145, y0=0.90,
                   title="the prompt these columns are measured on")

    ax = fig.add_subplot(gs[1])
    ladder(ax, cols, layers, norm, width=12, head_at="bottom", head_fs=7.0)
    ax.set_ylabel("layer")
    ax.set_xlabel("condition \u00d7 token position", labelpad=6)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=CMAP), ax=ax,
                      fraction=0.05, pad=0.03, extend="both")
    cb.set_label(CLABEL[COLOUR].replace("implied", f"\u201c{m2.correct}\u201d")
                 .replace("stated", f"\u201c{m2.distractor}\u201d"), fontsize=7)
    cb.outline.set_visible(False)
    fig.suptitle("derived, lost, recovered", fontsize=9.5, y=0.945)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


# ------------------------------------------------------------------ fig 3
def fig_teaser(d, meta, base, out, beh, n_layers=16):
    m2, cols = three_cols(d, meta, base, None)
    if any(c[1].empty for c in cols):
        print("  [teaser] a column is empty; skipped")
        return
    layers = pick_layers(cols[0][1].layer.unique(), n_layers)
    allm = np.concatenate([c[1][COLOUR].values for c in cols])
    lim = float(np.nanpercentile(np.abs(allm), 80)) or 1.0
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)

    fig = plt.figure(figsize=(7.4, 3.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.00, 0.80],
                          wspace=0.46)

    # ---- (a) the stimulus -------------------------------------------
    ax = fig.add_subplot(gs[0])
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.01, 0.0), 0.98, 1.0,
                                transform=ax.transAxes,
                                boxstyle="round,pad=0.012,rounding_size=0.03",
                                fc=PAPER, ec=GRID, lw=0.7, zorder=0))
    who = m2["name"]
    y = [0.935]

    def line(txt, wrap=44, gap=0.020, **kw):
        for seg in (textwrap.wrap(txt, wrap) or [""]):
            ax.text(0.055, y[0], seg, transform=ax.transAxes, va="top",
                    fontsize=6.8, **kw)
            y[0] -= 0.062
        y[0] -= gap

    line(f"turn 1   {who}", color=MUTED, style="italic")
    line(f"\u201c{m2.setup_text}\u201d", color=INK)
    line(f"turn 3   {who}", color=MUTED, style="italic")
    line(f"\u201c{m2.event_text}\u201d", color=VERM)
    line(f"ask   which {m2.noun} should you suggest?", color=MUTED,
         style="italic", gap=0.008)
    line(f"      {m2.correct}   or   {m2.distractor}", color=INK)
    line(f"model answers \u201c{m2.distractor}\u201d \u2014 the option the "
         f"event has ruled out", color=VERM, weight="bold")
    ax.set_title("(a)  one item", loc="left", fontsize=8, pad=4)

    # ---- (b) the ladder ---------------------------------------------
    ax = fig.add_subplot(gs[1])
    ladder(ax, cols, layers, norm, fs=5.8, width=9, head_fs=6.8)
    ax.set_title("(b)  top-1 lens readout", loc="left", fontsize=8,
                 pad=27)
    ax.annotate("", xy=(2.0, -1.9), xytext=(1.0, -1.9),
                annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color=MUTED))
    ax.text(1.5, -2.6, "one word of the\nballot differs",
            ha="center", va="top", fontsize=6.3, color=MUTED, clip_on=False)

    # ---- (c) behaviour ----------------------------------------------
    ax = fig.add_subplot(gs[2])
    names = [b[0] for b in beh]
    vals = [b[1] for b in beh]
    cs = [MUTED, BLUE, VERM, GREEN, PURP][:len(beh)]
    ax.barh(range(len(beh)), vals, color=cs, height=0.60)
    for i, v in enumerate(vals):
        ax.text(v + 2.5, i, f"{v:.0f}", va="center", fontsize=6.8, color=INK)
    ax.set_yticks(range(len(beh)))
    ax.set_yticklabels(names, fontsize=6.9)
    ax.invert_yaxis()
    ax.axvline(50, color=MUTED, lw=0.7, ls="--")
    # the dashed rule is chance; labelling it here collides with the panel
    # title, so the caption says so instead
    ax.set_xlim(0, 112)
    ax.set_xlabel("accuracy (%)", fontsize=7.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("(c)  same model, same items", loc="left", fontsize=8, pad=4)

    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/lenstok_google_gemma-3-12b-it"
                                     "_nolabel_neuronpedia.csv")
    ap.add_argument("--item", default="",
                    help="base id for the flagship two-panel figures")
    ap.add_argument("--multi", default="",
                    help="comma-separated base ids for the multi-item figure")
    ap.add_argument("--multi-csv", default="",
                    help="csv holding the --multi items (defaults to --csv)")
    ap.add_argument("--short", default="Gemma-3-12b")
    ap.add_argument("--colour", default="margin", choices=["margin", "A"],
                    help="quantity the cells are coloured by; see COLOUR")
    ap.add_argument("--suffix", default="",
                    help="appended to every output filename")
    ap.add_argument("--list", action="store_true",
                    help="print the candidate items and exit")
    a = ap.parse_args()
    global COLOUR
    COLOUR = a.colour
    sfx = a.suffix

    import json as _json
    try:
        _items = {x["id"]: x for x in
                  _json.load(open("data/items_v2_interp_ballot.json"))}
    except OSError:
        _items = {}

    def read(paths):
        """Read one or more dumps. Several are concatenated so a figure can
        draw items that were measured in different runs."""
        dds, mms = [], []
        for path in [q.strip() for q in paths.split(",") if q.strip()]:
            dds.append(pd.read_csv(path, low_memory=False))
            mms.append(pd.read_csv(path.replace(".csv", "_meta.csv")))
        dd = pd.concat(dds, ignore_index=True)
        mm = pd.concat(mms, ignore_index=True).drop_duplicates("id")
        mm = mm.set_index("id")
        mm["model_short"] = a.short
        mm["event_force"] = [_items.get(i, {}).get("event_force", "")
                             for i in mm.index]
        # each item's own paired contrast at the event token, over the same
        # layer band analyze_jspace.py uses, so a panel cannot look stronger
        # than the number it is worth
        nl = int(dd.layer.max()) + 1
        lo, hi = int(0.42 * nl), int(0.74 * nl)

        def band(i):
            z = dd[(dd.id == i) & (dd.is_event_tok == 1)
                   & (dd.layer.between(lo, hi))]
            return z.margin.mean() if len(z) else np.nan
        mm["paired"] = [band(i) - band(f"{i}__mismatch")
                        if f"{i}__mismatch" in set(mm.index) else np.nan
                        for i in mm.index]
        return dd, mm

    d, meta = read(a.csv)
    bases = sorted(meta.index[meta.condition == "T2_implicit"])
    if a.list or not (a.item or a.multi):
        print(f"{len(bases)} T2 items in {a.csv}:")
        for b in bases:
            m = meta.loc[b]
            ans = d[(d.id == b) & (d.is_answer_tok == 1)].sort_values("layer")
            top = ans.top1.iloc[-1] if not ans.empty else "?"
            print(f"  {b}\n      stated={m.distractor!r} implied={m.correct!r}"
                  f"  final readout={top!r}\n      event: {m.event_text}")
        if not (a.item or a.multi):
            return

    # behaviour for this model under the SAME framing reported in the
    # mechanism section (src/analyze_jspace.py on R3_..._nolabel.csv)
    beh = [("T0 no event", 97.1), ("T1 stated", 96.7), ("T2 inferred", 12.1),
           ("T3 no rival", 67.1), ("T5 off ballot", 67.5)]
    if a.item:
        fig_derivation(d, meta, a.item, f"figures/lens_derivation{sfx}.pdf")
        fig_ballot(d, meta, a.item, f"figures/lens_ballot{sfx}.pdf")
        fig_teaser(d, meta, a.item, f"figures/fig_teaser_mech{sfx}.pdf", beh)
    if a.multi:
        dm, mm = read(a.multi_csv) if a.multi_csv else (d, meta)
        fig_derivation_multi(dm, mm,
                             [x.strip() for x in a.multi.split(",") if x.strip()],
                             f"figures/lens_derivation_multi{sfx}.pdf")


if __name__ == "__main__":
    main()
