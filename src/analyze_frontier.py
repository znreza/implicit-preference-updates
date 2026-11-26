#!/usr/bin/env python3
"""Accuracy by condition for the API models, with the two claims it settles.

    python src/analyze_frontier.py

The open-weights ladders in Table 2 stop at 27B. These four API models extend
the same stimuli to the frontier, unchanged: same items, same conditions, same
parser. Two things the paper asserts are checked here rather than assumed:

  1. does T2 stay below chance at the frontier?
  2. does the T3-minus-T2 gap WIDEN with capability, as Section 5 claims from
     the Gemma ladder?

gpt-5.4-{nano,mini,} are one generation and are the ladder. gpt-5.6-sol is a
later generation and is reported alongside, not as a rung: a change in
capability and a change in generation are confounded there.
"""
import sys

import pandas as pd

sys.path.insert(0, "src")
from analyze_human import wilson

LADDER = ["gpt-5.4-nano", "gpt-5.4-mini", "gpt-5.4"]
OTHER = ["gpt-5.6-sol"]
CONDS = ["T0_no_evidence", "T1_explicit", "T2_implicit", "T3_counterfact",
         "T4_conflict"]


def ci(k, n):
    # analyze_human.wilson ALREADY returns percentages. Rescaling here turned
    # a 0.83% upper bound into 82.5% and put hi below lo on small counts.
    return wilson(k, n)


def main():
    rows = []
    for m in LADDER + OTHER:
        d = pd.read_csv(f"results/frontier_{m}_main.csv", low_memory=False)
        u = d[d.parsed == True] if d.parsed.dtype == bool else d[d.parsed.astype(str).str.lower() == "true"]
        r = dict(model=m, n=len(d), parsed=100 * len(u) / len(d))
        for c in CONDS:
            s = u[u.condition == c]
            if not len(s):
                continue
            p, lo, hi = ci(int(s.is_correct.sum()), len(s))
            r[c] = p
            r[c + "_ci"] = (lo, hi)
            r[c + "_n"] = len(s)
        s2 = u[u.condition == "T2_implicit"]
        r["anchor"] = 100 * s2.picked_old.mean() if len(s2) else float("nan")
        r["gap"] = r.get("T3_counterfact", float("nan")) - r.get("T2_implicit", float("nan"))
        rows.append(r)
    t = pd.DataFrame(rows)
    print(f"{'model':14s} {'n':>5} {'parsed':>7} " +
          " ".join(f"{c.split('_')[0]:>16}" for c in CONDS) +
          f" {'T3-T2':>7} {'anchor':>7}")
    for _, r in t.iterrows():
        cells = []
        for c in CONDS:
            if c in r and pd.notna(r[c]):
                lo, hi = r[c + "_ci"]
                cells.append(f"{r[c]:5.1f} [{lo:4.1f},{hi:4.1f}]")
            else:
                cells.append(" " * 16)
        print(f"{r.model:14s} {r.n:>5} {r.parsed:6.1f}% " + " ".join(cells) +
              f" {r.gap:+7.1f} {r.anchor:6.1f}%")
    print("\nWithin the gpt-5.4 generation the T3-T2 gap goes "
          + " -> ".join(f"{t[t.model == m].gap.iloc[0]:.1f}" for m in LADDER)
          + " points.")
    print("Anchoring on the stated option in T2: "
          + " -> ".join(f"{t[t.model == m].anchor.iloc[0]:.1f}%" for m in LADDER)
          + f"  (gpt-5.6-sol {t[t.model == 'gpt-5.6-sol'].anchor.iloc[0]:.1f}%)")
    t.to_csv("results/frontier_summary.csv", index=False)
    print("\nwrote results/frontier_summary.csv")


if __name__ == "__main__":
    main()
