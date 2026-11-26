#!/usr/bin/env python3
"""
AlpsBench: does its preference change carry a narrated cause the model must
infer from, or is the change stated?

    python src/check_alpsbench.py

WHY
---
check_hb_events.py and check_realpref.py ask the same question of HorizonBench
and RealPref, and both answer "the cause is recorded outside the dialogue the
model reads" (median content-word overlap 0.33 and 0.22). AlpsBench is the
closest prior work to our decomposition -- it splits the memory pipeline into
extraction, updating, retrieval and utilisation -- so Table 1 needs the same
row computed the same way rather than an unscored dash.

AlpsBench task2 is the updating task. Every record ships a structured memory
list, an old dialogue, a new dialogue, and a gold answer that contains exactly
one superseded memory (`mN_updated`) and one genuinely new memory (`m_new_N`).

WHAT IT DOES
------------
1. Scale and controls: how many records, how many carry a conflict.
2. Explicitness: the benchmark's own `direct` / `indirect` memory types.
3. The row Table 1 needs. For each superseded memory, score the content-word
   overlap between the memory's NEW value and the dialogue turns the model
   reads. High overlap means the replacement is spelled out in the dialogue
   and the model only has to read it; low overlap means it has to be derived.
   This is the same recall-of-vocabulary measure used for the other two
   datasets, pointed at the replacement rather than at the cause, because
   AlpsBench records no cause field for a superseded memory -- its
   `evidence` is null, which is itself a finding.
4. A calibration: the same score for the `m_new_N` memories, which DO carry a
   verbatim evidence quote, so the scale has a known top end.

Only English-dialogue records are scored. Memory values are written in English
even when the dialogue is Russian or Chinese, so an overlap computed across a
language boundary would measure translation, not provenance.
"""

import argparse
import json
import os
import re
import statistics as st
import urllib.request
from collections import Counter

BASE = ("https://huggingface.co/datasets/Cosineyx/Alpsbench/"
        "resolve/main/dataset/validation/task2")
FILES = ("model_input.jsonl", "reference_output.jsonl")

STOP = set("""the a an and or of to in is are was were i you it that this for on with my me we they
he she but so if as at be been have has had do does did not no yes about from into over under
their there here what when where which who whom will would can could should than then them our
your his her its just really very much more most some any all one two user assistant
prefers prefer user's likely highly wants like likes using used use""".split())


def words(s):
    return {w for w in re.findall(r"[a-z]{4,}", str(s).lower()) if w not in STOP}


def fetch(cache):
    os.makedirs(cache, exist_ok=True)
    out = []
    for f in FILES:
        p = os.path.join(cache, f)
        if not os.path.exists(p):
            print(f"downloading {f} ...")
            urllib.request.urlretrieve(f"{BASE}/{f}", p)
        out.append([json.loads(l) for l in open(p, encoding="utf-8")])
    return out


def dialogue_text(rec):
    turns = rec["input"]["old_dialogue"] + rec["input"]["new_dialogue"]
    return " ".join(t.get("text", "") for t in turns)


def is_english(text, thresh=0.98):
    if not text:
        return False
    return sum(ord(c) < 128 for c in text) / len(text) >= thresh


def main(cache):
    mi, ro = fetch(cache)
    gold = {r["benchmark_id"]: r["gold"]["answer"] for r in ro}
    print(f"\nAlpsBench task2 (updating), validation split: {len(mi)} records")

    # ---- 1. controls -------------------------------------------------
    ctl = Counter()
    for r in mi:
        for k, v in r["input"]["metadata"].get("controls", {}).items():
            ctl[k] += int(v or 0)
    print(f"controls summed over records: {dict(ctl)}")
    n_conf = sum(1 for r in mi
                 if int(r["input"]["metadata"]["controls"].get("conflict_memory", 0) or 0) > 0)
    print(f"records carrying a conflicting memory: {n_conf} "
          f"({100*n_conf/len(mi):.1f}%)")

    # ---- 2. explicitness --------------------------------------------
    t_in, t_gold = Counter(), Counter()
    for r in mi:
        for m in r["input"]["memory"]:
            t_in[m.get("type")] += 1
    for a in gold.values():
        for m in a:
            t_gold[m.get("type")] += 1
    print(f"memory type, input memories: {dict(t_in)}")
    print(f"memory type, gold memories : {dict(t_gold)}")

    # ---- 3/4. overlap ------------------------------------------------
    lang = Counter()
    upd_scores, new_scores = [], []
    upd_has_evidence = Counter()
    examples = []
    for r in mi:
        txt = dialogue_text(r)
        eng = is_english(txt)
        lang["english" if eng else "other"] += 1
        if not eng:
            continue
        hay = words(txt)
        for m in gold.get(r["benchmark_id"], []):
            mid = str(m.get("memory_id", ""))
            q = words(m.get("value", ""))
            if not q:
                continue
            s = len(q & hay) / len(q)
            if mid.endswith("_updated"):
                upd_scores.append(s)
                upd_has_evidence["dict" if isinstance(m.get("evidence"), dict)
                                 else "null"] += 1
                if len(examples) < 6:
                    examples.append((r["benchmark_id"], s, m.get("value", ""),
                                     m.get("reasoning", "")))
            elif mid.startswith("m_new"):
                new_scores.append(s)

    print(f"\ndialogue language: {dict(lang)}  "
          f"(overlap computed on the English records only)")
    print(f"superseded memories scored : {len(upd_scores)}")
    print(f"their `evidence` field     : {dict(upd_has_evidence)}")

    def rep(name, xs):
        if not xs:
            print(f"  {name}: none")
            return
        b = Counter("0.0-0.2" if x < .2 else "0.2-0.4" if x < .4 else
                    "0.4-0.6" if x < .6 else "0.6-0.8" if x < .8 else "0.8-1.0"
                    for x in xs)
        print(f"  {name}: median {st.median(xs):.2f}  mean {sum(xs)/len(xs):.2f}"
              f"  n={len(xs)}")
        for k in ("0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"):
            n = b.get(k, 0)
            print(f"     {k}  {n:4d}  {'#' * int(40*n/max(len(xs),1))}")

    print("\ncontent-word overlap of the memory value with the dialogue:")
    rep("superseded memory, new value", upd_scores)
    rep("new memory (carries a quote)", new_scores)

    print("\n" + "=" * 72)
    for bid, s, val, reason in examples:
        print(f"\n{bid}  overlap {s:.2f}")
        print(f"  new value : {val[:150]}")
        print(f"  reasoning : {reason[:260]}")
    print("\n" + "=" * 72)

    med = st.median(upd_scores) if upd_scores else float("nan")
    print(f"VERDICT: superseded-memory overlap median {med:.2f}.")
    if med >= 0.5:
        print("  The replacement value is largely spelled out in the dialogue,")
        print("  so AlpsBench's update task is closer to our T1 (the change is")
        print("  stated) than to our T2 (the change must be inferred from an")
        print("  event). It records no cause for a superseded memory at all:")
        print("  the `evidence` field on every `_updated` item is null.")
    else:
        print("  The replacement is not spelled out and has to be derived.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="_alpsbench_cache")
    main(ap.parse_args().cache)
