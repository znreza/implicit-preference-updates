#!/usr/bin/env python3
"""Merged Figure 1: the behavioural finding and the mechanism in one figure.

    python src/figs/teaser_merged.py          # writes all three versions

Three layouts, to be chosen between rather than all kept:

  v1  three columns   problem -> mechanism -> attempted repair
  v2  two framed panels, "The problem" | "What we find", the reference layout
  v3  2x2 grid, one claim per quadrant

All three draw the SAME item (Aisha, calling -> texting) and the same measured
numbers. Nothing here is computed: every figure reads its numbers from the
constants below, each annotated with the file it came from, so a stale number
is visible in the diff rather than buried in a plotting call.
"""
import os

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

# WARM replaces Okabe-Ito vermillion (#D55E00). The orange read as too hot
# across every figure; #B4495A is a warm crimson that keeps the warm/cool
# split against BLUE and GREEN. Validated light-mode with the dataviz
# validator: lightness band, chroma floor, CVD separation, normal-vision
# floor (worst adjacent dE 24.5) and contrast all pass.
BLUE, WARM, GREEN, PURP = "#0072B2", "#B4495A", "#009E73", "#8C5AA8"
VERM = WARM                      # name kept so older call sites still read
INK, MUTED, GRID, PAPER = "#1a1a1a", "#5a5a5a", "#dcdcdc", "#f7f6f2"
TINT_B, TINT_V, TINT_G, TINT_N = "#eaf1f7", "#f8ecef", "#e9f5f1", "#f2f4f5"
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Arial Unicode MS", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "text.color": INK,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "figure.dpi": 200,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
})
CMAP = LinearSegmentedColormap.from_list(
    "margin", [WARM, "#f0e6e9", "#eeeeee", "#e2efe9", GREEN])

LENS = ("results/lenstok_google_gemma-3-12b-it_nolabel_neuronpedia_zr")
ITEM = "communication_hearing_r0_T2_implicit_t4_p60_v0"

# ---- measured numbers, with provenance -------------------------------
# Table 2 (probe, Qwen3.5-9B) and analyze_human.py
BEH = [("T0  no event", 100.0, MUTED),
       ("T1  user states it", 99.8, BLUE),
       ("T2  event implies it", 5.4, WARM),
       ("T3  rival removed", 66.7, GREEN)]
HUMAN = 100.0                      # analyze_human.py, n=15, CI [79.6,100.0]
# analyze_jspace.py on R3_google_gemma-3-12b-it_nolabel.csv
BALLOT = "+20.1"
ATTEN = "15%"
# src/analyze_frontier.py
FRONTIER = [("gpt-5.4-nano", 0.0), ("gpt-5.4-mini", 3.7),
            ("gpt-5.4", 13.4), ("gpt-5.6-sol", 22.1)]
# steer_google_gemma-3-12b-it_nolabel_word_n60.csv, L26
STEER = [(0.0, 10.0, 97.5, 99.2), (0.05, 23.3, 99.2, 80.8),
         (0.10, 46.7, 98.3, 46.7), (0.20, 87.5, 97.5, 10.0),
         (0.40, 95.8, 98.3, 3.3)]
os.makedirs("figures", exist_ok=True)


def load():
    d = pd.read_csv(LENS + ".csv", low_memory=False)
    m = pd.read_csv(LENS + "_meta.csv").set_index("id")
    return d, m.loc[ITEM]


def esc(t):
    t = str(t).replace("\n", "\\n")
    lead = t.startswith(" ")
    t = "".join(c for c in t if ord(c) > 31 and ord(c) != 127).strip()
    return ("·" + t) if lead and t else (t or "□")


def ladder(ax, d, layers, fs=6.0, width=9, titles=True):
    """T2@event | T2@answer | T5@answer, cells printing the top-1 readout."""
    t5 = ITEM.replace("_T2_implicit_", "_T5_offballot_")
    cols = [("T2\nevent", d[(d.id == ITEM) & (d.is_event_tok == 1)]),
            ("T2\nanswer", d[(d.id == ITEM) & (d.is_answer_tok == 1)]),
            ("T5\nanswer", d[(d.id == t5) & (d.is_answer_tok == 1)])]
    M = np.full((len(layers), 3), np.nan)
    T = np.empty((len(layers), 3), dtype=object)
    for j, (_, sub) in enumerate(cols):
        s = sub.set_index("layer")
        for i, L in enumerate(layers):
            if L in s.index:
                M[i, j] = float(s.loc[L, "margin"])
                T[i, j] = s.loc[L, "top1"]
    lim = float(np.nanpercentile(np.abs(M), 80)) or 1.0
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
    ax.imshow(M, cmap=CMAP, norm=norm, aspect="auto", origin="lower",
              interpolation="nearest")
    for i in range(len(layers)):
        for j in range(3):
            if T[i, j] is not None and not pd.isna(M[i, j]):
                t = esc(T[i, j])
                ax.text(j, i, t if len(t) <= width else t[:width - 1] + "…",
                        ha="center", va="center", fontsize=fs, color=INK)
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels([f"L{l}" for l in layers], fontsize=6.2)
    ax.set_xticks(range(3))
    ax.set_xticklabels([c[0] for c in cols] if titles else ["", "", ""],
                       fontsize=6.6)
    ax.xaxis.set_ticks_position("bottom")
    for j, (lab, col) in enumerate((("built", GREEN), ("lost", WARM),
                                    ("recovered", GREEN))):
        ax.text(j, len(layers) - 0.36, lab, ha="center", va="bottom",
                fontsize=6.3, style="italic", color=col)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)


def pick(all_layers, k):
    ls = sorted(set(int(x) for x in all_layers))
    idx = np.linspace(0, len(ls) - 1, k).round().astype(int)
    return [ls[i] for i in sorted(set(idx))]


def stimulus(ax, m, fs=6.9, compact=False):
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, transform=ax.transAxes,
                 boxstyle="round,pad=0.010,rounding_size=0.03",
                 fc=PAPER, ec=GRID, lw=0.8, zorder=0))
    y = [0.93]
    lh = 0.085 if compact else 0.075

    def row(tag, txt, col=INK, wrap=40, style="normal", weight="normal"):
        import textwrap
        ax.text(0.04, y[0], tag, transform=ax.transAxes, va="top",
                fontsize=fs - 0.9, color=MUTED, style="italic")
        for seg in (textwrap.wrap(txt, wrap) or [""]):
            ax.text(0.24, y[0], seg, transform=ax.transAxes, va="top",
                    fontsize=fs, color=col, style=style, weight=weight)
            y[0] -= lh
        y[0] -= 0.018

    row("turn 1", f"{m['name']}: “{m.setup_text}”")
    row("turn 3", f"{m['name']}: “{m.event_text}”", col=VERM)
    row("turns 2,4", "[ two unrelated requests ]", col=MUTED, style="italic")
    row("ask", f"which {m.noun} should you suggest?", col=MUTED,
        style="italic")
    row("ballot", f"{m.correct}   or   {m.distractor}", weight="bold")
    ax.text(0.04, y[0] - 0.01,
            f"the model answers “{m.distractor}” — the option\n"
            f"the event has ruled out",
            transform=ax.transAxes, va="top", fontsize=fs, color=VERM,
            weight="bold")


def behbars(ax, title=True):
    names = [b[0] for b in BEH]
    ax.barh(range(len(BEH)), [b[1] for b in BEH],
            color=[b[2] for b in BEH], height=0.6)
    for i, b in enumerate(BEH):
        ax.text(b[1] + 2.5, i, f"{b[1]:.0f}" if b[1] >= 99.9 or b[1] < 10
                else f"{b[1]:.1f}", va="center", fontsize=6.6)
    ax.barh([len(BEH)], [HUMAN], color="none", edgecolor=GREEN, lw=1.2,
            height=0.6, hatch="///")
    ax.text(HUMAN + 2.5, len(BEH), f"{HUMAN:.0f}", va="center", fontsize=6.6)
    ax.set_yticks(range(len(BEH) + 1))
    ax.set_yticklabels(names + ["human, same items"], fontsize=6.6)
    ax.invert_yaxis()
    ax.axvline(50, color=MUTED, lw=0.7, ls="--")
    ax.set_xlim(0, 118)
    ax.set_xlabel("accuracy (%)", fontsize=7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)


def steerplot(ax):
    a = [s[0] for s in STEER]
    ax.plot(a, [s[1] for s in STEER], "-o", color=VERM, ms=3.6, lw=1.6,
            label="T2  inferred")
    ax.plot(a, [s[2] for s in STEER], "-o", color=BLUE, ms=3.6, lw=1.6,
            label="T1  stated")
    ax.plot(a, [s[3] for s in STEER], "-o", color=MUTED, ms=3.6, lw=1.6,
            ls="--", label="T0  nothing changed")
    ax.set_xlabel("steering strength $\\alpha$", fontsize=7)
    ax.set_ylabel("accuracy (%)", fontsize=7)
    ax.set_ylim(-5, 108)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=6.0, frameon=False, loc="center right")


def frontierplot(ax):
    ax.bar(range(len(FRONTIER)), [f[1] for f in FRONTIER], color=VERM,
           width=0.6)
    for i, f in enumerate(FRONTIER):
        ax.text(i, f[1] + 2, f"{f[1]:.1f}", ha="center", fontsize=6.4)
    ax.axhline(50, color=MUTED, lw=0.7, ls="--")
    ax.text(len(FRONTIER) - 0.5, 52, "chance", ha="right", fontsize=6.2,
            color=MUTED)
    ax.set_xticks(range(len(FRONTIER)))
    ax.set_xticklabels([f[0].replace("gpt-", "") for f in FRONTIER],
                       fontsize=6.2, rotation=20, ha="right")
    ax.set_ylim(0, 62)
    ax.set_ylabel("T2 accuracy (%)", fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)


def panel_label(ax, txt, x=-0.02, y=1.06):
    ax.text(x, y, txt, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="left")


# ==================================================== v1: three columns
def v1():
    d, m = load()
    layers = pick(d[d.id == ITEM].layer.unique(), 16)
    fig = plt.figure(figsize=(7.4, 4.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.18, 0.80, 1.02],
                          height_ratios=[1.0, 0.46], wspace=0.42, hspace=0.62)

    ax = fig.add_subplot(gs[0, 0]); stimulus(ax, m)
    panel_label(ax, "A   The task, and the failure")
    axi = fig.add_subplot(gs[1, 0]); behbars(axi)
    axi.set_title("Qwen3.5-9B, 2310 items \u00b7 human n=15", loc="left",
                  fontsize=6.4, color=MUTED, pad=3)

    ax = fig.add_subplot(gs[0, 1]); ladder(ax, d, layers)
    panel_label(ax, "B   Where it is lost")
    ax.set_ylabel("layer", fontsize=7)
    ax.text(0.5, -0.215, "the two answer columns differ by one\nword of "
            "the ballot", transform=ax.transAxes, ha="center", va="top",
            fontsize=6.0, color=MUTED, linespacing=1.4)

    ax = fig.add_subplot(gs[0, 2]); steerplot(ax)
    panel_label(ax, "C   And why it cannot be patched")
    ax.set_title("a vector that fixes T2 destroys T0", loc="left",
                 fontsize=6.6, color=MUTED, pad=2)
    axn = fig.add_subplot(gs[1, 1:]); frontierplot(axn)
    axn.set_title("the same failure at the frontier (T2, API models)",
                  loc="left", fontsize=6.6, color=MUTED, pad=3)
    fig.savefig("figures/fig1_merged_v1.pdf", bbox_inches="tight")
    plt.close(fig); print("wrote figures/fig1_merged_v1.pdf")


# =============================================== v2: two framed panels
def v2():
    d, m = load()
    layers = pick(d[d.id == ITEM].layer.unique(), 14)
    fig = plt.figure(figsize=(7.6, 4.6))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.24], wspace=0.12)

    # ---- left frame: the problem
    L = fig.add_subplot(outer[0]); L.axis("off")
    L.add_patch(FancyBboxPatch((0.01, 0.005), 0.98, 0.99,
                transform=L.transAxes, boxstyle="round,pad=0.008,rounding_size=0.02",
                fc="white", ec=BLUE, lw=1.8, zorder=0))
    L.text(0.06, 0.965, "The problem", fontsize=9.4, fontweight="bold",
           transform=L.transAxes, va="top")
    L.text(0.06, 0.915, "a preference the user never restates",
           fontsize=6.8, style="italic", color=MUTED,
           transform=L.transAxes, va="top")
    axs = L.inset_axes([0.07, 0.38, 0.86, 0.46]); stimulus(axs, m, fs=6.4)
    axb = L.inset_axes([0.14, 0.07, 0.78, 0.25]); behbars(axb)

    # ---- right frame: what we find
    R = fig.add_subplot(outer[1]); R.axis("off")
    R.add_patch(FancyBboxPatch((0.01, 0.005), 0.98, 0.99,
                transform=R.transAxes, boxstyle="round,pad=0.008,rounding_size=0.02",
                fc="white", ec=VERM, lw=1.8, zorder=0))
    R.text(0.045, 0.965, "What we find", fontsize=9.4, fontweight="bold",
           transform=R.transAxes, va="top")
    R.text(0.045, 0.915, "the model derives the consequence, then sets it aside",
           fontsize=6.8, style="italic", color=MUTED,
           transform=R.transAxes, va="top")

    axl = R.inset_axes([0.08, 0.09, 0.34, 0.68]); ladder(axl, d, layers, fs=5.4)
    axl.set_title("1.  built, lost, recovered", loc="left", fontsize=7.2,
                  fontweight="bold", pad=16)
    axl.set_ylabel("layer", fontsize=6.6)

    axf = R.inset_axes([0.60, 0.50, 0.34, 0.27]); frontierplot(axf)
    axf.set_title("2.  and at the frontier", loc="left", fontsize=7.2,
                  fontweight="bold", pad=4)
    axt = R.inset_axes([0.60, 0.09, 0.34, 0.27]); steerplot(axt)
    axt.set_title("3.  no clean repair", loc="left", fontsize=7.2,
                  fontweight="bold", pad=4)
    fig.savefig("figures/fig1_merged_v2.pdf", bbox_inches="tight")
    plt.close(fig); print("wrote figures/fig1_merged_v2.pdf")


# ========================================================= v3: 2x2 grid
def v3():
    d, m = load()
    layers = pick(d[d.id == ITEM].layer.unique(), 13)
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.80],
                          width_ratios=[1.05, 1.0], hspace=0.46, wspace=0.34)

    ax = fig.add_subplot(gs[0, 0]); stimulus(ax, m, fs=6.6)
    panel_label(ax, "A   One item")

    ax = fig.add_subplot(gs[0, 1]); behbars(ax)
    panel_label(ax, "B   Models fail it; a person does not")
    ax.set_title("Qwen3.5-9B, 2310 items · human n=15",
                 loc="left", fontsize=6.4, color=MUTED, pad=2)

    ax = fig.add_subplot(gs[1, 0]); ladder(ax, d, layers, fs=5.4)
    panel_label(ax, "C   The lens: built, lost, recovered")
    ax.set_ylabel("layer", fontsize=6.6)

    ax = fig.add_subplot(gs[1, 1]); steerplot(ax)
    panel_label(ax, "D   The repair that is not one")
    ax.set_title("steering fixes T2 and destroys T0", loc="left",
                 fontsize=6.4, color=MUTED, pad=2)
    fig.savefig("figures/fig1_merged_v3.pdf", bbox_inches="tight")
    plt.close(fig); print("wrote figures/fig1_merged_v3.pdf")




def head(ax, letter, title, sub="", wrap=52, fs=8.4, subfs=6.6,
         xoff=-2, top=7, lead=1.55, subgap=1.85):
    """Panel heading: bold letter + wrapped title, then a muted subtitle.

    Line spacing is in POINTS, not axes fractions. The earlier version spaced
    lines as a fraction of axes height, so the same `lh` that looked right on
    a tall panel crushed the lines together on a short one -- panel E is 0.44
    the height of panel A and its two lines collided. Offsetting from the
    axes' top-left corner in points makes the leading identical everywhere.

      lead    multiple of the font size between title lines
      subgap  multiple of the SUBTITLE size between the last title line and it
    """
    import textwrap
    lines = textwrap.wrap(f"{letter}   {title}", wrap) or [letter]
    line_h = fs * lead
    sub_h = subfs * subgap
    y = top + (len(lines) - 1) * line_h + (sub_h if sub else 0)
    for ln in lines:
        ax.annotate(ln, xy=(0, 1), xycoords="axes fraction",
                    xytext=(xoff, y), textcoords="offset points",
                    fontsize=fs, fontweight="bold", va="bottom", ha="left",
                    annotation_clip=False)
        y -= line_h
    if sub:
        ax.annotate(sub, xy=(0, 1), xycoords="axes fraction",
                    xytext=(xoff, y + line_h - sub_h * 0.92),
                    textcoords="offset points", fontsize=subfs, color=MUTED,
                    va="bottom", ha="left", annotation_clip=False)


# =========================================================== shared titles
A_T = "An event changes what the user needs"
B_T = "Models fail to derive the change, a human does not"
# NOTE: the Gemma arm is read with the NEURONPEDIA JACOBIAN lens. R-lens
# (camilablank) is published for Qwen3.5-4B/9B only, so naming this panel
# "R-lens" would be wrong. See src/modal_jspace_v2.KNOWN_LENSES / CB_DIR.
C_T = "Jacobian lens: the model derives the consequence, then sets it aside"
D_T = "Steering fixes the inference and breaks something else"
# Panels A-D are an ILLUSTRATION, not the results table: the behavioural bars
# come from one model and the lens panels from another (the lens panels need a
# model that answers in option WORDS, which Qwen does not). Naming one and not
# the other implied a single model produced all of it, and naming both put two
# model names in a figure whose job is to show the shape of the finding. So
# neither is named here; Table 2, Table 4 and Section 7 carry the attribution,
# and the caption states which model each panel uses.
MODEL = ""
LENSMODEL = ""


def frontierbars(ax, horizontal=False):
    lab = [f[0].replace("gpt-", "") for f in FRONTIER]
    val = [f[1] for f in FRONTIER]
    if horizontal:
        ax.barh(range(len(val)), val, color=WARM, height=0.6)
        for i, v in enumerate(val):
            ax.text(v + 2, i, f"{v:.1f}", va="center", fontsize=6.4)
        ax.set_yticks(range(len(val))); ax.set_yticklabels(lab, fontsize=6.4)
        ax.invert_yaxis()
        ax.axvline(50, color=MUTED, lw=0.7, ls="--")
        ax.set_xlim(0, 60); ax.set_xlabel("T2 accuracy (%)", fontsize=7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    else:
        frontierplot(ax)


# ==================================================== v4: v3 + frontier strip
def v4():
    d, m = load()
    layers = pick(d[d.id == ITEM].layer.unique(), 13)
    fig = plt.figure(figsize=(7.3, 6.9))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.00, 0.82, 0.44],
                          width_ratios=[1.06, 1.0], hspace=0.78, wspace=0.44)

    ax = fig.add_subplot(gs[0, 0]); stimulus(ax, m, fs=6.6)
    head(ax, "A", A_T, wrap=44)

    ax = fig.add_subplot(gs[0, 1]); behbars(ax)
    head(ax, "B", B_T, wrap=44)

    ax = fig.add_subplot(gs[1, 0]); ladder(ax, d, layers, fs=5.4)
    head(ax, "C", C_T, wrap=40)
    ax.set_ylabel("layer", fontsize=6.6)

    ax = fig.add_subplot(gs[1, 1]); steerplot(ax)
    head(ax, "D", D_T, "held-out items", wrap=44)

    ax = fig.add_subplot(gs[2, :]); frontierbars(ax, horizontal=True)
    head(ax, "E", "The same failure at the frontier",
         "T2 accuracy, four API models, identical stimuli", wrap=90)
    fig.savefig("figures/fig1_merged_v4.pdf", bbox_inches="tight")
    plt.close(fig); print("wrote figures/fig1_merged_v4.pdf")


# ============================== v5: strict 2x2, frontier folded into panel B
def v5():
    d, m = load()
    layers = pick(d[d.id == ITEM].layer.unique(), 13)
    fig = plt.figure(figsize=(7.3, 5.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.00, 0.86],
                          width_ratios=[1.06, 1.0], hspace=0.66, wspace=0.46)

    ax = fig.add_subplot(gs[0, 0]); stimulus(ax, m, fs=6.6)
    head(ax, "A", A_T, wrap=44)

    # B: the four conditions on one model, then T2 across the API ladder,
    # separated by a rule so the two groups are not read as one series.
    ax = fig.add_subplot(gs[0, 1])
    names = [b[0] for b in BEH] + ["human, same items"]
    vals = [b[1] for b in BEH] + [HUMAN]
    cols = [b[2] for b in BEH] + ["none"]
    for i, (v, c) in enumerate(zip(vals, cols)):
        if c == "none":
            ax.barh([i], [v], color="none", edgecolor=GREEN, lw=1.2,
                    height=0.62, hatch="///")
        else:
            ax.barh([i], [v], color=c, height=0.62)
        ax.text(v + 2.5, i, f"{v:.0f}" if v >= 99.9 or v < 10 else f"{v:.1f}",
                va="center", fontsize=6.5)
    off = len(vals) + 0.6
    for j, f in enumerate(FRONTIER):
        ax.barh([off + j], [f[1]], color=WARM, height=0.62, alpha=0.85)
        ax.text(f[1] + 2.5, off + j, f"{f[1]:.1f}", va="center", fontsize=6.5)
        names.append("   " + f[0].replace("gpt-", "") + "  (T2)")
    ax.axhline(len(vals) - 0.2, color=GRID, lw=0.9)
    ax.set_yticks(list(range(len(vals))) + [off + j for j in range(len(FRONTIER))])
    ax.set_yticklabels(names, fontsize=6.4)
    ax.invert_yaxis()
    ax.axvline(50, color=MUTED, lw=0.7, ls="--")
    ax.set_xlim(0, 118); ax.set_xlabel("accuracy (%)", fontsize=7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    head(ax, "B", B_T, "conditions above the rule; frontier models below",
         wrap=44)

    ax = fig.add_subplot(gs[1, 0]); ladder(ax, d, layers, fs=5.4)
    head(ax, "C", C_T, wrap=40)
    ax.set_ylabel("layer", fontsize=6.6)

    ax = fig.add_subplot(gs[1, 1]); steerplot(ax)
    head(ax, "D", D_T, "held-out items", wrap=44)
    fig.savefig("figures/fig1_merged_v5.pdf", bbox_inches="tight")
    plt.close(fig); print("wrote figures/fig1_merged_v5.pdf")


if __name__ == "__main__":
    v1(); v2(); v3(); v4(); v5()
