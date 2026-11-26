#!/usr/bin/env python3
"""
Build the ballot-only control: T2 with the stated preference off the ballot.

    python src/make_ballot_control.py
    python src/make_ballot_control.py --items data/items_v2.json \
        --out data/items_v2_ballot.json

WHY
---
The lens run showed the answer-position margin flipping from -22 (T2) to +6
(T3) once the stated preference is off the ballot, which is the paper's
"competition" claim measured internally. But T3 changes TWO things at once: it
withholds the stated preference AND it swaps in a different event with a
different target. So that contrast is ballot + event, not ballot alone.

T5_offballot changes exactly one thing. It keeps T2's conversation, T2's
event, T2's `old`, and T2's correct answer, and only replaces the DISTRACTOR:

    T2            options = { new (correct),  old  }        <- old on ballot
    T5_offballot  options = { new (correct),  third }       <- old off ballot

`third` is the state that is neither `old` nor `new`. It is recovered from the
T4_conflict item of the same base, whose `old` field is by construction
`_conflict_state(attr, ev)` -- a state not in (ev.from, ev.to). Verified: zero
items where that value collides with `old` or `new`.

If the answer-position margin recovers under T5 the way it does under T3, the
cause is the presence of the stated preference among the choices and nothing
else. If it does not recover, then T3's effect was carried by its different
event and the competition claim does not hold in the simple form.

SCOPE
-----
Only bases that HAVE a T4 item can be built, i.e. attributes with three or more
states; two-state attributes have no third option and are skipped. That is
reported, not silent. Pair T2 against T5 within base -- they are exact minimal
pairs -- rather than comparing marginal means over different item sets.

The input file is never modified. Output is a new file containing every
original item plus the T5 items.
"""

import argparse
import json
import os
import re
from collections import Counter


def base_key(it):
    return (re.sub(r"_T\d[_a-z]*_t\d+_p\d+_v\d+(_f[a-z]{3})?$", "", it["id"]),
            it["n_turns"], it["event_pos"], it.get("setup_frame", "requirement"))


def build(items):
    by = {}
    for i in items:
        by.setdefault(base_key(i), {})[i["condition"]] = i

    out, skipped = [], Counter()
    for k, m in by.items():
        t2, t4 = m.get("T2_implicit"), m.get("T4_conflict")
        if t2 is None:
            continue
        if t4 is None:
            skipped["no third state (attribute has <3 states)"] += 1
            continue
        third = t4["old"]
        if third in (t2["old"], t2["new"]):
            skipped["third state collides with old/new"] += 1
            continue
        c = dict(t2)
        c["condition"] = "T5_offballot"
        c["id"] = t2["id"].replace("_T2_implicit_", "_T5_offballot_")
        # the ONLY change: who the correct answer is competing against
        c["distractor"] = third
        c["control_of"] = t2["id"]
        c["third_state"] = third
        out.append(c)
    return out, skipped


def main(a):
    items = json.load(open(a.items))
    print(f"read {len(items)} items from {a.items}")
    new, skipped = build(items)
    print(f"built {len(new)} T5_offballot items")
    for r, n in skipped.items():
        print(f"  skipped {n} bases: {r}")

    # ---- checks that matter before this is used for anything -------------
    byid = {i["id"]: i for i in items}
    bad = []
    for c in new:
        t2 = byid[c["control_of"]]
        if c["correct"] != t2["correct"]:
            bad.append((c["id"], "correct answer changed"))
        if c["event_text"] != t2["event_text"]:
            bad.append((c["id"], "event text changed"))
        if c["setup_text"] != t2["setup_text"]:
            bad.append((c["id"], "setup changed"))
        if c["old"] != t2["old"]:
            bad.append((c["id"], "old changed"))
        if c["seed"] != t2["seed"]:
            bad.append((c["id"], "seed changed -- fillers would differ"))
        if c["distractor"] == t2["distractor"]:
            bad.append((c["id"], "distractor NOT changed"))
        if c["distractor"] in (c["old"], c["correct"]):
            bad.append((c["id"], "distractor collides with old or correct"))
    print(f"single-variable check: {len(bad)} violations"
          + (f" (e.g. {bad[:3]})" if bad else " -- only the distractor differs"))
    if bad:
        raise SystemExit("refusing to write a file that is not a minimal pair")

    attrs = sorted({c["attribute"] for c in new})
    print(f"attributes covered: {len(attrs)} of "
          f"{len({i['attribute'] for i in items})}  {attrs}")

    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(
            a.tokenizer, token=os.environ.get("HF_TOKEN"))
        def nt(w):
            return len(tok.encode(" " + w, add_special_tokens=False))
        multi = sorted({c["distractor"] for c in new if nt(c["distractor"]) != 1})
        print(f"single-token check on the new distractors under {a.tokenizer}: "
              + ("all single-token" if not multi else f"MULTI-TOKEN {multi}"))

    merged = items + new
    json.dump(merged, open(a.out, "w"))
    print(f"\nwrote {a.out}: {len(merged)} items "
          f"({len(items)} original + {len(new)} new)")
    print(f"{a.items} is unchanged")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items_v2_interp.json")
    ap.add_argument("--out", default="data/items_v2_interp_ballot.json")
    ap.add_argument("--tokenizer", default="google/gemma-3-12b-it")
    main(ap.parse_args())
