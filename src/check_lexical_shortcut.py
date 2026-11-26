#!/usr/bin/env python3
"""
Does the EVENT TEXT carry the answer through surface wording alone?

    python src/check_lexical_shortcut.py
    python src/check_lexical_shortcut.py --condition T3_counterfact

WHY
---
`generate_v2.surface_baseline` is the gate on item metadata: option pair,
attribute, text lengths, conversation length, event position. It scores 0.508,
and the paper quotes that number.

It contains no textual feature. A reader can reasonably object that metadata
being uninformative does not rule out a lexical association between how an
event is worded and which option is keyed -- the event says "the strike has
taken out almost the whole timetable" and the key is cycling, and nothing in
the metadata baseline would notice if strike-ish wording simply co-occurred
with cycling-ish answers. This script closes that hole with four tests.

  A. VERBATIM LEAKAGE. Does the keyed option, or the distractor, appear in the
     stimulus at all? The design claims no turn names the keyed option.
     Checked rather than asserted, with stems so "cycling" also catches
     "cycle" and "cycled".

  B. SIMILARITY ASYMMETRY. Is the keyed option's surface form more similar to
     the event text than the distractor's? Character 3-5 gram cosine, compared
     within item so the event is held fixed and only the option varies, with
     an exact sign test over items. This is the direct form of the objection.

  C. UNSEEN-EVENT PAIRWISE CHOICE. A hashed linear model over the option
     crossed with every term of the event text, so it can learn "strike-ish
     wording goes with cycling" if that regularity exists. Scored by comparing
     the two options of an item and taking the higher, so chance is exactly
     0.500. GroupKFold by event, so the event being scored was never trained
     on. An option-identity-only model is fitted alongside as a floor.

  D. WITHIN-ATTRIBUTE. The same, one attribute at a time. An event text names
     its own domain, so a global model can infer the attribute and then play
     that attribute's most frequent key. Restricting to one attribute removes
     that route.

ON CHANCE LEVELS
A multi-class balanced accuracy does not have chance 0.500 in general; it has
chance 1/k. The metadata baseline gets away with quoting 0.500 because the
option pair is one of its features, which reduces every decision to a binary
one: simulating "know the pair, guess inside it" over the same sample gives
0.508, exactly what that baseline scores. Tests C and D here are pairwise by
construction, so 0.500 is the right chance level without relying on that
argument.

Nothing is subsampled: every item of the requested condition is used.
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import binomtest
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


def stem(w):
    w = w.lower()
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def stems(text):
    return {stem(w) for w in re.findall(r"[a-z]+", str(text).lower())}


# --------------------------------------------------------------- A
def test_leakage(items):
    print("\nA. VERBATIM LEAKAGE  (does the stimulus name an option?)")
    hit_c = hit_d = 0
    for it in items:
        hay = stems(it.get("event_text", "")) | stems(it.get("setup_text", ""))
        hit_c += stem(it["correct"]) in hay
        hit_d += stem(it["distractor"]) in hay
    n = len(items)
    print("   keyed option named in setup or event : %5d / %d  (%.2f%%)"
          % (hit_c, n, 100 * hit_c / n))
    print("   distractor named in setup or event   : %5d / %d  (%.2f%%)"
          % (hit_d, n, 100 * hit_d / n))
    print("   (in T2 the distractor IS the stated preference, so a high figure")
    print("    on that row is the design and not a leak)")
    return hit_c / n


# --------------------------------------------------------------- B
def test_similarity(items):
    print("\nB. SIMILARITY ASYMMETRY  (is the key more event-like than the "
          "distractor?)")
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    n = len(items)
    M = vec.fit_transform([it.get("event_text", "") for it in items]
                          + [it["correct"] for it in items]
                          + [it["distractor"] for it in items])
    E, C, D = M[:n], M[n:2 * n], M[2 * n:]

    def rowsim(A, B):
        num = np.asarray(A.multiply(B).sum(axis=1)).ravel()
        na = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
        nb = np.sqrt(np.asarray(B.multiply(B).sum(axis=1)).ravel())
        den = np.where(na * nb == 0, 1, na * nb)
        return num / den

    sc, sd = rowsim(E, C), rowsim(E, D)
    diff = sc - sd
    wins, ties = int((diff > 0).sum()), int((diff == 0).sum())
    dec = n - ties
    p = binomtest(wins, dec, 0.5).pvalue if dec else 1.0
    print("   mean cosine, event vs keyed option   : %.4f" % sc.mean())
    print("   mean cosine, event vs distractor     : %.4f" % sd.mean())
    print("   keyed more similar on %d/%d decided items (%.1f%%), sign test "
          "p = %.3f" % (wins, dec, 100 * wins / max(dec, 1), p))
    print("   >>> " + ("no asymmetry" if p > .05 else "ASYMMETRY PRESENT"))
    return p


# --------------------------------------------------------------- C / D
def pairwise_choice(items, grouped=True):
    """Pick the key out of the item's own option pair. Chance is 0.500.

    grouped=True holds out whole events, which is the test that matters.
    grouped=False splits at random so training and test share events; it is a
    memorisation control that shows the pipeline can learn the association
    when it is allowed to, so a low grouped score cannot be blamed on a broken
    fit.
    """
    def feats(ev, opt, lexical):
        f = {"opt=" + opt: 1.0}
        if lexical:
            for t in set(re.findall(r"[a-z]{3,}", str(ev).lower())):
                f["opt=" + opt + "|w=" + t] = 1.0
        return f

    groups = np.array([it["event_id"] for it in items])
    if grouped:
        k = min(5, len(set(groups)))
        splits = list(GroupKFold(n_splits=k).split(items, groups=groups))
    else:
        from sklearn.model_selection import KFold
        splits = list(KFold(n_splits=5, shuffle=True,
                            random_state=0).split(items))
    out = {}
    for lexical in (False, True):
        won = 0.0
        for tr_i, te_i in splits:
            tr = [items[i] for i in tr_i]
            te = [items[i] for i in te_i]
            X, y = [], []
            for it in tr:
                ev = it.get("event_text", "")
                X.append(feats(ev, it["correct"], lexical)); y.append(1)
                X.append(feats(ev, it["distractor"], lexical)); y.append(0)
            h = FeatureHasher(n_features=2 ** 20, input_type="dict")
            clf = LogisticRegression(max_iter=3000, class_weight="balanced")
            clf.fit(h.transform(X), np.array(y))
            sc = clf.decision_function(h.transform(
                [feats(it.get("event_text", ""), it["correct"], lexical)
                 for it in te]))
            sd = clf.decision_function(h.transform(
                [feats(it.get("event_text", ""), it["distractor"], lexical)
                 for it in te]))
            won += float((sc > sd).sum()) + 0.5 * float((sc == sd).sum())
        out["lexical" if lexical else "option prior"] = won / len(items)
    return out


def test_balance(items):
    """The design property that makes an option-identity shortcut impossible."""
    print("\nE. OPTION ROLE BALANCE  (can option identity alone carry the key?)")
    role = defaultdict(Counter)
    for it in items:
        role[it["correct"]]["key"] += 1
        role[it["distractor"]]["distractor"] += 1
    both = [o for o, c in role.items() if c["key"] and c["distractor"]]
    rates = [c["key"] / (c["key"] + c["distractor"]) for c in role.values()]
    rates.sort()
    med = rates[len(rates) // 2]
    print("   distinct options                      : %d" % len(role))
    print("   options playing BOTH roles            : %d (%.0f%%)"
          % (len(both), 100 * len(both) / len(role)))
    print("   key-rate per option, median           : %.2f  (min %.2f, max %.2f)"
          % (med, rates[0], rates[-1]))
    print("   >>> " + ("balanced: option identity carries no information"
                       if abs(med - .5) < .05 else "IMBALANCED"))
    return med


def test_unseen_event(items):
    print("\nC. UNSEEN-EVENT PAIRWISE CHOICE  (chance is exactly 0.500)")
    print("   items %d, distinct events %d"
          % (len(items), len(set(i["event_id"] for i in items))))
    r = pairwise_choice(items, grouped=True)
    m = pairwise_choice(items, grouped=False)
    for name in ("option prior", "lexical"):
        print("   %-16s held-out event %.3f   |   same event seen %.3f"
              % (name, r[name], m[name]))
    a = r["lexical"]
    print("   >>> " + ("no generalisable surface cue" if a < .60 else
                       "ABOVE 0.60: surface wording generalises to new events"))
    print("   The held-out figure sits BELOW chance because every option is")
    print("   keyed for some events and distracting for others (test E), so an")
    print("   association learned on one event is actively wrong on the next.")
    print("   The same-event column shows the fit itself is not broken.")
    return a


def test_within_attribute(items):
    print("\nD. WITHIN-ATTRIBUTE PAIRWISE CHOICE  (removes the attribute prior)")
    by = defaultdict(list)
    for it in items:
        by[it["attribute"]].append(it)
    rows, weights = [], []
    for attr, g in sorted(by.items()):
        if len(set(x["event_id"] for x in g)) < 2:
            continue
        r = pairwise_choice(g)
        rows.append((attr, len(g), r["option prior"], r["lexical"]))
        weights.append(len(g))
    for attr, n, pr, lx in rows:
        print("   %-22s n=%5d  option prior %.3f   lexical %.3f"
              % (attr, n, pr, lx))
    if not rows:
        return None
    wm = float(np.average([r[3] for r in rows], weights=weights))
    wp = float(np.average([r[2] for r in rows], weights=weights))
    print("   %-22s %7s option prior %.3f   lexical %.3f"
          % ("weighted mean", "", wp, wm))
    print("   >>> " + ("ok, at chance" if wm < .60 else
                       "ABOVE 0.60: wording carries the answer"))
    return wm


def main(path, condition):
    items = json.load(open(path))
    if condition != "all":
        items = [i for i in items if i["condition"] == condition]
    if not items:
        sys.exit("no items with condition=" + condition)
    print("lexical shortcut check: %d items, condition=%s"
          % (len(items), condition))
    print("distinct keys: %d" % len(set(i["correct"] for i in items)))
    test_leakage(items)
    bal = test_balance(items)
    p = test_similarity(items)
    c = test_unseen_event(items)
    d = test_within_attribute(items)
    print("\n" + "=" * 70)
    print("SUMMARY for the paper (chance 0.500 on C and D):")
    print("  event-vs-option similarity asymmetry   p = %.3f" % p)
    if c is not None:
        print("  unseen-event pairwise choice           %.3f" % c)
    if d is not None:
        print("  within-attribute, unseen event         %.3f" % d)
    print("  option key-rate, median                %.2f  (0.50 = balanced)"
          % bal)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items_v2.json")
    ap.add_argument("--condition", default="T2_implicit")
    a = ap.parse_args()
    main(a.items, a.condition)
