#!/usr/bin/env python3
"""
Paired analysis of the J-space runs.

    python src/analyze_jspace.py results/jspace_*_LADDER.csv

WHAT IT DOES
------------
Per model, and paired within base item, because every contrast here is a
minimal pair:

  CONTROL   T2 vs T2_mismatch at the EVIDENCE position. Same item, same
            everything, event swapped for one from another attribute. If the
            margin does not need the right event, the evidence-position signal
            is topical salience and not event-to-preference inference.

  BALLOT    T5_offballot vs T2 at the ANSWER position. Same item, same event,
            same correct answer; the distractor swaps from the stated
            preference to a third state, so exactly one word of the prompt
            changes.

  BEHAVIOUR the model's own forced choice, to be read against Table 2.

TWO THINGS THIS GETS RIGHT THAT THE FIRST PASS DID NOT
------------------------------------------------------
1. READOUT SELECTION. A model that answers "A" cannot be scored on the value
   words and vice versa. The readout is chosen per model by which token pair
   actually carries probability mass at the answer position, and reported.

2. THE MASS FILTER IS ANSWER-POSITION ONLY. Whether the model is about to emit
   an option word is a fact about the ANSWER position. The EVIDENCE position
   sits earlier in the sequence, before the question and the options, and
   attention is causal -- so it cannot depend on how the prompt ends. Filtering
   evidence-position rows by answer-position mass discards items for an
   irrelevant reason; on the Qwen cloze run it threw away 60% of them. Verified
   empirically: the same T2 evidence-position rows measured under the cloze and
   list framings correlate at r=0.99994 (mean |diff| 0.078 on margins of
   magnitude 5-9, i.e. bf16 noise).

   A letter readout is identically zero at the evidence position -- letters
   bind to values only near the output -- so the CONTROL is reported only for
   models whose word readout is usable.
"""

import argparse
import glob
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

BASE_RE = re.compile(r"_T\d[_a-z]*_t\d+_p\d+_v\d+(__mismatch)?$")
CONDS = ["T0_no_evidence", "T1_explicit", "T2_implicit", "T3_counterfact",
         "T5_offballot", "T2_mismatch"]


def load(path):
    d = pd.read_csv(path, low_memory=False)
    d["base"] = d.id.map(lambda i: BASE_RE.sub("", str(i)))
    return d


def readout(d):
    """Which token pair does this model actually use at the answer position?"""
    if "letter_mass" not in d.columns:
        return "word", d.word_mass.median(), float("nan")
    w, l = d.word_mass.median(), d.letter_mass.median()
    return ("letter" if l > w else "word"), w, l


def band(d, pos, lo, hi, cond, col):
    s = d[(d.position == pos) & (d.layer.between(lo, hi)) & (d.condition == cond)]
    return s.groupby("base")[col].mean()


def paired(d, pos, lo, hi, a, b, col, label):
    x, y = band(d, pos, lo, hi, a, col), band(d, pos, lo, hi, b, col)
    j = pd.concat([x, y], axis=1, keys=["a", "b"]).dropna()
    if len(j) < 5:
        print(f"   {label:34s} n={len(j)} -- too few pairs")
        return None
    dd = j.a - j.b
    boot = np.array([np.mean(np.random.choice(dd, len(dd), replace=True))
                     for _ in range(4000)])
    lo_ci, hi_ci = np.percentile(boot, [2.5, 97.5])
    p = wilcoxon(j.a, j.b).pvalue
    print(f"   {label:34s} n={len(j):3d}  {a.split('_')[0]} {j.a.mean():+8.3f}"
          f"  {b.split('_')[0]} {j.b.mean():+8.3f}  diff {dd.mean():+8.3f}"
          f"  [{lo_ci:+.2f},{hi_ci:+.2f}]  {int((dd>0).sum())}/{len(dd)}"
          f"  p={p:.2g}")
    return dd.mean(), p


def main(paths):
    rows = []
    for path in paths:
        d = load(path)
        model = d.model.iloc[0]
        frm = d.framing.iloc[0] if "framing" in d.columns else "?"
        mode, wmed, lmed = readout(d)
        col = "margin_letter" if mode == "letter" else "margin"
        bcol = "beh_correct_letter" if mode == "letter" else "beh_correct"
        mass = d.letter_mass if mode == "letter" else d.word_mass
        nlay = int(d.layer.max()) + 1

        print(f"\n{'='*78}\n{model}   framing={frm}   readout={mode.upper()}"
              f"   (word mass {wmed:.3f}, letter mass {lmed:.3f})")

        # behaviour: one row per (item, order)
        u = d.drop_duplicates(["id", "order"])
        acc = u.groupby("condition")[bcol].mean() * 100
        print("   behaviour: " + "  ".join(
            f"{c.split('_')[0]} {acc[c]:.1f}%" for c in CONDS if c in acc.index))

        # ANSWER position: filter by the mass of the readout actually used
        ans = d[(d.position == "answer") & (mass >= 0.10)]
        hi = nlay - 1
        lo = int(0.62 * nlay)          # upper ~third of the stack
        print(f"   BALLOT (answer, layers {lo}-{hi}, mass-filtered):")
        r = paired(ans, "answer", lo, hi, "T5_offballot", "T2_implicit", col,
                   "T5_offballot vs T2 (ballot only)")
        paired(ans, "answer", lo, hi, "T3_counterfact", "T2_implicit", col,
               "T3 vs T2 (ballot AND event)")

        # EVIDENCE position. Two corrections over the first version:
        #  - never mass-filtered: the filter is a fact about the ANSWER
        #    position, and the evidence position precedes it causally;
        #  - ALWAYS the word margin, whatever readout the answer position
        #    uses. Letters are identically zero here (the option list has not
        #    been read yet), and the question is whether the model is disposed
        #    toward the event-implied VALUE. Selecting one readout per model
        #    and applying it to both positions was wrong and silently skipped
        #    the control on every letter-answering model.
        ev = d[d.position == "evidence"]
        elo, ehi = int(0.42 * nlay), int(0.74 * nlay)
        print(f"   CONTROL (evidence, layers {elo}-{ehi}, unfiltered, "
              f"WORD margin):")
        paired(ev, "evidence", elo, ehi, "T2_implicit", "T2_mismatch",
               "margin", "T2 vs mismatched event")
        paired(ev, "evidence", 0, int(0.22 * nlay), "T2_implicit",
               "T2_mismatch", "margin", "same, early layers")
        rows.append(dict(model=model, framing=frm, readout=mode,
                         ballot=r[0] if r else np.nan,
                         ballot_p=r[1] if r else np.nan))
    if len(rows) > 1:
        print(f"\n{'='*78}\nBALLOT EFFECT ACROSS MODELS")
        t = pd.DataFrame(rows)
        for _, x in t.iterrows():
            print(f"   {x.model:30s} {x.readout:7s} {x.ballot:+8.3f}"
                  f"  p={x.ballot_p:.2g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args()
    files = [f for p in a.paths for f in sorted(glob.glob(p))]
    if not files:
        sys.exit("no files matched")
    main(files)
