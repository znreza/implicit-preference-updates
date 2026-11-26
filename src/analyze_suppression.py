#!/usr/bin/env python3
"""
The promotion/suppression decomposition, all models.

    python src/analyze_suppression.py

WHAT IT COMPUTES
----------------
The paper's event-token margin is log p(new) - log p(old). It only rises when
the model leans TOWARD the unnamed option, so it reads a PULL event correctly
and misreads a PUSH event: a push event is a sentence about the option it
eliminates, so it raises log p(old) and the difference cancels.

Every attribute has exactly three states, so each item has one THIRD state that
neither turn names and the event is not about. Against that neutral reference,

    A = log p(new)   - log p(third)      promotion of the implied option
    B = log p(old)   - log p(third)      what happens to the stated option
    A - B                                 = the margin the paper reports

each paired against the item's own mismatched-event twin (dA, dB).

WHY THE THIRD STATE IS NEEDED AT ALL
------------------------------------
The mismatched-event control swaps in an event from a DIFFERENT attribute, so
the real event lifts that attribute's whole vocabulary relative to it. The
absolute-shift table below shows this directly: on Gemma-3-12b push items,
log p rises by +8.57 (new), +9.18 (old) and +4.80 (third). Subtracting the
third state removes the shared lift and leaves the option-specific part.
"""
import glob
import re

import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu, wilcoxon

BASE = re.compile(r"_T\d[_a-z]*_t\d+_p\d+_v\d+(__mismatch)?$")
NAME = {"google/gemma-3-4b-it": "Gemma-3-4b", "google/gemma-3-12b-it": "Gemma-3-12b",
        "google/gemma-3-27b-it": "Gemma-3-27b", "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B",
        "Qwen/Qwen3.5-4B": "Qwen3.5-4B", "Qwen/Qwen3.5-9B": "Qwen3.5-9B"}
ORDER = ["Gemma-3-4b", "Gemma-3-12b", "Gemma-3-27b",
         "Qwen2.5-7B", "Qwen3.5-4B", "Qwen3.5-9B"]


def load(path):
    d = pd.read_csv(path, low_memory=False)
    d["base"] = d.id.map(lambda i: BASE.sub("", str(i)))
    nl = int(d.layer.max()) + 1
    lo, hi = int(0.42 * nl), int(0.74 * nl)
    return d, lo, hi


def pairs(d, lo, hi, cols):
    ev = d[(d.position == "evidence") & (d.layer.between(lo, hi))]
    g = lambda c, col: ev[ev.condition == c].groupby("base")[col].mean()
    parts, keys = [], []
    for col in cols:
        parts += [g("T2_implicit", col), g("T2_mismatch", col)]
        keys += [f"{col}_t2", f"{col}_mm"]
    j = pd.concat(parts, axis=1, keys=keys).dropna()
    force = {b: f for b, f in zip(d.base, d.event_force)
             if isinstance(f, str) and f}
    j["force"] = [force.get(b) for b in j.index]
    return j


def cell(x):
    p = wilcoxon(x).pvalue if len(x) > 5 else float("nan")
    return f"{x.mean():+6.2f} (p={p:.2g})", x.mean(), p


def main():
    files = sorted(glob.glob("results/supp_*.csv"))
    rows, abs_rows = [], []
    for f in files:
        d, lo, hi = load(f)
        m = NAME.get(d.model.iloc[0], d.model.iloc[0])
        j = pairs(d, lo, hi, ["A", "B", "lp_new", "lp_old", "lp_third"])
        j["dA"], j["dB"] = j.A_t2 - j.A_mm, j.B_t2 - j.B_mm
        for lab in ("all", "pull", "push"):
            s = j if lab == "all" else j[j.force == lab]
            sa, ma, pa = cell(s.dA)
            sb, mb, pb = cell(s.dB)
            rows.append(dict(model=m, group=lab, n=len(s), dA=ma, pA=pa,
                             dB=mb, pB=pb, layers=f"{lo}-{hi}"))
        for lab in ("pull", "push"):
            s = j[j.force == lab]
            abs_rows.append(dict(
                model=m, group=lab, n=len(s),
                d_new=(s.lp_new_t2 - s.lp_new_mm).mean(),
                d_old=(s.lp_old_t2 - s.lp_old_mm).mean(),
                d_third=(s.lp_third_t2 - s.lp_third_mm).mean()))
        a, b = j[j.force == "push"], j[j.force == "pull"]
        rows[-1]["mw_dA"] = mannwhitneyu(a.dA, b.dA).pvalue
        rows[-1]["mw_dB"] = mannwhitneyu(a.dB, b.dB).pvalue

    t = pd.DataFrame(rows)
    t["model"] = pd.Categorical(t.model, ORDER, ordered=True)
    t = t.sort_values(["model", "group"])
    print("\n=== dA (promotion of the implied option) and dB (the stated "
          "option), paired vs. the mismatched twin ===")
    for g in ("pull", "push", "all"):
        s = t[t.group == g]
        print(f"\n-- {g} --")
        print(f"{'model':13s} {'n':>4} {'dA':>9} {'p':>9} {'dB':>9} {'p':>9}")
        for _, r in s.iterrows():
            print(f"{str(r.model):13s} {r.n:>4} {r.dA:>+9.2f} {r.pA:>9.2g} "
                  f"{r.dB:>+9.2f} {r.pB:>9.2g}")
    push = t[t.group == "push"]
    print(f"\npush dA positive in {int((push.dA > 0).sum())}/6 models, "
          f"sign test p={binomtest(int((push.dA > 0).sum()), 6, 0.5).pvalue:.3f}"
          f"; individually p<0.05 in {int((push.pA < 0.05).sum())}/6")
    print(f"push dB positive in {int((push.dB > 0).sum())}/6 models, "
          f"individually p<0.05 in {int((push.pB < 0.05).sum())}/6")
    pull = t[t.group == "pull"].set_index("model")
    print("\npush dA as a share of pull dA: " + ", ".join(
        f"{str(r.model)} {100 * r.dA / pull.loc[r.model].dA:.0f}%"
        for _, r in push.iterrows()))

    a = pd.DataFrame(abs_rows)
    a["model"] = pd.Categorical(a.model, ORDER, ordered=True)
    print("\n=== absolute log-prob shift vs. the mismatched twin (no reference "
          "token) -- shows the attribute-wide lift the third state removes ===")
    print(f"{'model':13s} {'group':>5} {'D new':>8} {'D old':>8} {'D third':>8}")
    for _, r in a.sort_values(["model", "group"]).iterrows():
        print(f"{str(r.model):13s} {r.group:>5} {r.d_new:>+8.2f} "
              f"{r.d_old:>+8.2f} {r.d_third:>+8.2f}")
    t.to_csv("results/suppression_summary.csv", index=False)
    print("\nwrote results/suppression_summary.csv")


if __name__ == "__main__":
    main()
