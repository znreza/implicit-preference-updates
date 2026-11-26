#!/usr/bin/env python3
"""
Decompose the event-token margin into promotion and suppression.

    modal run src/modal_suppression.py --models "google/gemma-3-12b-it"

THE PROBLEM THIS EXISTS TO SOLVE
--------------------------------
The paper's margin is  log p(new) - log p(old)  at the event token. It rises
only when the model leans TOWARD the unnamed option, so it detects a PULL event
("the new job has me at four sites a day, none near a station" -> driving) and
is blind to a PUSH event ("I fractured my wrist" -> not cycling). Worse than
blind: a push event is a sentence ABOUT the option it eliminates, so it raises
log p(old) by topicality and drives the margin DOWN. Measured that way, pull
items give +10.15 on Gemma-3-12b and push items give -0.71 (n=69/51,
Mann-Whitney p=6e-06; the same split holds in all six models).

That is a property of the instrument, not a finding about the model -- push
items are in fact answered MORE accurately than pull items. So we need a
readout that separates "the new option went up" from "the old option went up".

THE DECOMPOSITION, AND WHY IT NEEDS NO NEW STIMULI
--------------------------------------------------
Every attribute in the dataset has exactly THREE states, so each item has a
uniquely determined THIRD option: the state that neither turn names and that
the event is not about. It is the topically neutral reference this measurement
was missing. Writing t for it,

    A = log p(new) - log p(third)     promotion of the option the event implies
    B = log p(old) - log p(third)     what happens to the option the user stated
    A - B = the margin the paper already reports

Each is then paired against the item's own mismatched-event twin, exactly as
in analyze_jspace.py, so item-level word frequencies cancel:

    dA = A(T2) - A(T2_mismatch)       is the inference present?
    dB = B(T2) - B(T2_mismatch)       is the stated option suppressed (<0) or
                                      merely made salient by the event (>0)?

PREDICTIONS, WRITTEN DOWN BEFORE THE RUN
----------------------------------------
  pull items:  dA > 0,  dB ~ 0      -> margin rises (what we already see)
  push items:  dA > 0,  dB > 0      -> margin cancels, but the inference IS
                                       there and dA finds it
  if instead:  dA ~ 0 on push        -> the inference really is absent for push
                                       events, the behavioural advantage of
                                       push items comes from somewhere else,
                                       and the paper should say so

Either outcome is reportable. The first rescues half the dataset; the second
is a sharper negative than what we have now.

BUILT-IN CORRECTNESS CHECK
--------------------------
dA - dB must reproduce the paired margin that analyze_jspace.py computes on
R3_google_gemma-3-12b-it_nolabel.csv (+10.15 pull, -0.71 push). It is the same
quantity by construction, measured on the same items with the same framing, so
a mismatch means this script is wrong and the run prints it either way.

ONE MODEL FIRST. Gemma-3-12b: the largest effect, and the only family that
reads out on option WORDS at both positions, which is what lets a third word be
scored at all. If dA separates, the other five are one flag change.
"""

import os

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.7.0", "transformers>=5.5", "accelerate",
                 "numpy>=2.0", "pandas", "scipy", "huggingface_hub",
                 "sentencepiece", "protobuf")
    .run_commands(
        "git clone --depth 1 https://github.com/anthropics/jacobian-lens /opt/jlens",
        "pip install -e /opt/jlens")
    .add_local_dir("src", "/root/src")
    .add_local_file("data/items_v2_interp_ballot.json",
                    "/root/data/items_v2_interp_ballot.json")
)
app = modal.App("jspace-suppression")
vol = modal.Volume.from_name("jspace-v2-out", create_if_missing=True)
OUT, MIN = "/out", 60
SEC = [modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})]
GPU_FOR = {"google/gemma-3-12b-it": "L40S", "google/gemma-3-4b-it": "A10G",
           "google/gemma-3-27b-it": "A100-80GB", "google/gemma-3-1b-it": "A10G",
           "Qwen/Qwen3.5-9B": "L40S", "Qwen/Qwen3.5-4B": "A10G",
           "Qwen/Qwen2.5-7B-Instruct": "L40S"}


@app.function(image=image, gpu="L40S", timeout=180 * MIN,
              volumes={OUT: vol}, secrets=SEC)
def run(model_id: str = "google/gemma-3-12b-it", framing: str = "nolabel",
        lens_src: str = "neuronpedia", n_per_cond: int = 120, seed: int = 0):
    import json
    import sys
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, "/root/src")
    import jlens
    import pandas as pd
    import torch
    import transformers
    import modal_jspace_v2 as J

    kw = dict(token=os.environ.get("HF_TOKEN") or None)
    tok = transformers.AutoTokenizer.from_pretrained(model_id, **kw)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    model = jlens.from_hf(hf, tok)
    repo, fn = J.resolve_lens(model_id, lens_src)
    lens = jlens.JacobianLens.from_pretrained(repo, filename=fn)
    print(f"[{model_id}] lens {lens_src} :: {fn}", flush=True)

    # ---- the third state, per attribute -----------------------------
    raw = json.load(open("/root/data/items_v2_interp_ballot.json"))
    states = {}
    for x in raw:
        states.setdefault(x["attribute"], set()).update(
            [x["old"], x["new"], x["correct"], x["distractor"]])
    bad = {a: sorted(v) for a, v in states.items() if len(v) != 3}
    if bad:
        raise SystemExit(f"the third-state reference assumes exactly three "
                         f"states per attribute; these differ: {bad}")
    print(f"[{model_id}] 3 states in each of {len(states)} attributes",
          flush=True)

    def single(w):
        return len(tok.encode(" " + w, add_special_tokens=False)) == 1

    drop = sorted({a for a, v in states.items()
                   if not all(single(w) for w in v)})
    if drop:
        print(f"[{model_id}] EXCLUDED {drop}: the THIRD state is scored here "
              f"as well as old/new, so all three must be single tokens. This "
              f"gate is therefore stricter than the one in modal_jspace_v2, "
              f"and the excluded attributes are reported so the item sets can "
              f"be compared.")

    items = J.load_items(n_per_cond, seed, ["T1_explicit", "T2_implicit"],
                         4, 0.6, "requirement", exclude_attrs=drop,
                         items_file="items_v2_interp_ballot.json")
    pool = J.load_items(0, seed, ["T2_implicit"], 4, 0.6, "requirement",
                        exclude_attrs=drop,
                        items_file="items_v2_interp_ballot.json")
    mism = J.make_mismatch([i for i in items
                            if i["condition"] == "T2_implicit"], pool, seed)
    items = items + mism
    from collections import Counter
    print(f"[{model_id}] {len(items)} prompts: "
          f"{dict(Counter(i['condition'] for i in items))}", flush=True)

    rows = []
    for n, it in enumerate(items):
        prompt, prefix, _ = J.build_prompt(it, framing, 0, 4, 0.6, tok=tok)
        if prompt is None:
            continue
        ev_pos = len(tok(prefix).input_ids) - 1
        third = (states[it["attribute"]] - {it["old"], it["new"]})
        if len(third) != 1:
            continue
        third = third.pop()
        ids = {w: tok.encode(" " + w, add_special_tokens=False)[0]
               for w in (it["new"], it["old"], third)}
        ll, ml, _ = lens.apply(model, prompt, positions=[ev_pos, -1])
        for layer, lg in ll.items():
            for pi, pname in enumerate(("evidence", "answer")):
                lp = torch.log_softmax(lg[pi].float(), -1)
                rows.append(dict(
                    model=model_id, id=it["id"], attribute=it["attribute"],
                    condition=it["condition"], position=pname,
                    framing=framing, lens_src=lens_src, layer=int(layer),
                    event_force=it.get("event_force", ""),
                    event_type=it.get("event_type", ""),
                    new=it["new"], old=it["old"], third=third,
                    lp_new=float(lp[ids[it["new"]]]),
                    lp_old=float(lp[ids[it["old"]]]),
                    lp_third=float(lp[ids[third]])))
        if n % 40 == 0:
            print(f"   {n}/{len(items)}", flush=True)

    df = pd.DataFrame(rows)
    # A, B and the margin they must add back up to
    df["A"] = df.lp_new - df.lp_third
    df["B"] = df.lp_old - df.lp_third
    df["margin"] = df.lp_new - df.lp_old
    out = (f"{OUT}/supp_{model_id.replace('/', '_')}_{framing}_"
           f"{lens_src}_n{n_per_cond}.csv")
    df.to_csv(out, index=False)
    vol.commit()
    print(f"\nwrote {out} ({len(df):,} rows)")

    # ---- the answer the run exists to give, printed from the log ----
    import re as _re
    import numpy as np
    base = lambda i: _re.sub(r"_T\d[_a-z]*_t\d+_p\d+_v\d+(__mismatch)?$", "", i)
    df["base"] = df.id.map(base)
    nl = int(df.layer.max()) + 1
    lo, hi = int(0.42 * nl), int(0.74 * nl)
    ev = df[(df.position == "evidence") & (df.layer.between(lo, hi))]
    g = lambda c, col: ev[ev.condition == c].groupby("base")[col].mean()
    force = {b: f for b, f in zip(df.base, df.event_force) if f}
    print(f"\nEVENT TOKEN, layers {lo}-{hi}, paired T2 minus its own "
          f"mismatched twin:")
    print(f"{'subgroup':>10} {'n':>4} {'dA promote new':>16} "
          f"{'dB stated opt':>15} {'dA-dB margin':>14}")
    out_rows = []
    for lab in ("all", "pull", "push"):
        j = pd.concat([g("T2_implicit", "A"), g("T2_mismatch", "A"),
                       g("T2_implicit", "B"), g("T2_mismatch", "B")],
                      axis=1, keys=["a2", "am", "b2", "bm"]).dropna()
        if lab != "all":
            j = j[[force.get(b) == lab for b in j.index]]
        if not len(j):
            continue
        dA, dB = (j.a2 - j.am), (j.b2 - j.bm)
        from scipy.stats import wilcoxon
        pa = wilcoxon(dA).pvalue if len(dA) > 5 else float("nan")
        pb = wilcoxon(dB).pvalue if len(dB) > 5 else float("nan")
        print(f"{lab:>10} {len(j):>4} {dA.mean():>+9.2f} p={pa:<7.1g} "
              f"{dB.mean():>+8.2f} p={pb:<7.1g} {dA.mean()-dB.mean():>+9.2f}")
        out_rows.append((lab, len(j), dA.mean(), pa, dB.mean(), pb))
    print("\nHOW TO READ THIS")
    print("  dA > 0 on PUSH  -> the inference IS built for push events and the")
    print("                     old margin was hiding it behind topicality.")
    print("                     dB > 0 then says the event makes the stated")
    print("                     option MORE likely, which is the confound.")
    print("  dA ~ 0 on PUSH  -> no inference at this position for push events;")
    print("                     the current write-up stands and gets sharper.")
    ref = {"google/gemma-3-12b-it": "+10.15 pull / -0.71 push"}.get(model_id)
    print(f"\nCHECK: dA-dB above must match the paired margin analyze_jspace.py"
          f"\n       reports for this model"
          + (f" ({ref})." if ref else ".")
          + " The mismatched twins are"
          "\n       redrawn here, so expect agreement to ~0.2, not exactly.")
    return out


@app.local_entrypoint()
def main(models: str = "google/gemma-3-12b-it", framing: str = "nolabel",
         lens_src: str = "neuronpedia", n_per_cond: int = 120, seed: int = 0):
    for m in [x.strip() for x in models.split(",") if x.strip()]:
        g = GPU_FOR.get(m, "L40S")
        print(f"{m}: requesting {g}")
        run.with_options(gpu=g).remote(m, framing, lens_src, n_per_cond, seed)
