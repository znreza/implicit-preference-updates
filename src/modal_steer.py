#!/usr/bin/env python3
"""
A fix that is not a hint: steer away the stated preference's pull.

    modal run src/modal_steer.py --models "Qwen/Qwen3.5-9B" --pilot
    modal run src/modal_steer.py --models "Qwen/Qwen3.5-9B" --n-train 60 --n-test 60

WHY THIS VECTOR AND NOT ANOTHER
-------------------------------
The lens work established three things. (1) The event-implied value IS derived
at the event token, at full strength relative to being told. (2) Only ~7% of it
reaches the answer token. (3) Removing the stated preference from the BALLOT --
one word of the prompt -- flips the decision (T5 vs T2, p=4.6e-21 on
Qwen3.5-9B).

(3) says the failure is competition, not absence. So the intervention should
remove the competitor, and the internal analogue of "take it off the ballot" is
a contrastive direction between the two conditions that differ ONLY in that:

    d_l  =  mean_train( h_l[answer] | T5 )  -  mean_train( h_l[answer] | T2 )

then at test time  h_l[answer] += alpha * d_l.

WHY THIS COUNTS AS A FIX RATHER THAN A HINT
-------------------------------------------
Every intervention in the paper so far either changes the stimulus (casual
phrasing), removes the distractor (T3), or tells the model the task structure
(name the event). None ships. This one is different on three counts:
  * it is fitted ONCE on a training split and applied unchanged to held-out
    items, so nothing item-specific leaks;
  * it never uses the correct answer -- the contrast is between two prompt
    FORMATS, not between right and wrong;
  * at test time the prompt is the ordinary T2 prompt, unmodified.

THE EVALUATION IS TWO-SIDED, ON PURPOSE
---------------------------------------
Section 6 of the paper says every loosening that helps T2 also makes the model
override explicit requests in T1 -- a frontier, not a ladder. So a steering
result that reports only T2 is not evidence of anything. We report T1 at every
alpha as well. The claim is only interesting if T2 rises while T1 holds; if
both move, the vector has merely slid along the same frontier and should be
reported as such.

CONTROLS
--------
  alpha = 0        the unsteered run, so the sweep contains its own baseline
  random direction a norm-matched Gaussian, to show the effect is not "any
                   perturbation of this size helps"
  T0               should not improve: its answer is the stated preference, so
                   a vector that suppresses the stated preference must HURT it.
                   T0 getting better would mean we are just boosting whichever
                   option is keyed, i.e. a hint after all.
"""

import os

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    # transformers 4.56 does not know model_type `qwen3_5`. The jspace image
    # gets away with pinning it because `pip install -e /opt/jlens` requires
    # transformers>=5.5 and silently upgrades; this image has no jlens, so
    # pin the version the local venv is verified against instead.
    .pip_install("torch==2.7.0", "transformers==5.16.1", "accelerate",
                 "numpy>=2.0", "pandas", "huggingface_hub", "sentencepiece",
                 "protobuf")
    .add_local_dir("src", "/root/src")
    .add_local_file("data/items_v2_interp_ballot.json",
                    "/root/data/items_v2_interp_ballot.json")
)
app = modal.App("jspace-steer")
vol = modal.Volume.from_name("jspace-v2-out", create_if_missing=True)
OUT, MIN = "/out", 60
SEC = [modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})]
GPU_FOR = {"Qwen/Qwen3.5-9B": "L40S", "Qwen/Qwen3.5-4B": "A10G",
           "google/gemma-3-12b-it": "L40S", "google/gemma-3-27b-it": "A100-80GB"}


class AddAt:
    """Forward hook that adds a vector at one position of one block's output.

    jlens.ActivationRecorder only reads; steering needs a write. Kept minimal
    on purpose: one block, one position, one addend.
    """

    def __init__(self, block, pos, vec, scale):
        self.block, self.pos, self.vec, self.scale = block, pos, vec, scale
        self.h = None

    def __enter__(self):
        def hook(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            t[:, self.pos, :] += self.scale * self.vec.to(t.dtype)
            return out
        self.h = self.block.register_forward_hook(hook)
        return self

    def __exit__(self, *e):
        self.h.remove()


@app.function(image=image, gpu="L40S", timeout=180 * MIN,
              volumes={OUT: vol}, secrets=SEC)
def run(model_id: str, n_train: int = 60, n_test: int = 60, seed: int = 0,
        layers: str = "", alphas: str = "0,0.05,0.1,0.2,0.4",
        pilot: bool = False, framing: str = "", readout: str = ""):
    import sys
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, "/root/src")
    import numpy as np
    import pandas as pd
    import torch
    import transformers
    import modal_jspace_v2 as J

    if pilot:
        n_train, n_test, alphas = 24, 24, "0,0.05,0.1,0.2,0.4"
    tok_kw = dict(token=os.environ.get("HF_TOKEN") or None)
    tok = transformers.AutoTokenizer.from_pretrained(model_id, **tok_kw)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", **tok_kw).eval()
    blocks = J.decoder_blocks(model)
    nlay = len(blocks)
    lays = ([int(x) for x in layers.split(",")] if layers
            else [int(0.55 * nlay), int(0.70 * nlay), int(0.85 * nlay)])
    alist = [float(a) for a in alphas.split(",")]
    print(f"[{model_id}] {nlay} layers; steering at {lays}; alphas {alist}")

    conds = ["T0_no_evidence", "T1_explicit", "T2_implicit", "T5_offballot"]
    items = J.load_items(n_train + n_test, seed, conds, 4, 0.6, "requirement",
                         items_file="items_v2_interp_ballot.json")
    bases = sorted({J.re.sub(r"_T\d[_a-z]*_t\d+_p\d+_v\d+$", "", i["id"])
                    for i in items}) if hasattr(J, "re") else None
    import re as _re
    bases = sorted({_re.sub(r"_T\d[_a-z]*_t\d+_p\d+_v\d+$", "", i["id"])
                    for i in items})
    rng = np.random.RandomState(seed)
    rng.shuffle(bases)
    tr, te = set(bases[:n_train]), set(bases[n_train:n_train + n_test])
    bof = lambda it: _re.sub(r"_T\d[_a-z]*_t\d+_p\d+_v\d+$", "", it["id"])
    print(f"[{model_id}] {len(tr)} train bases, {len(te)} test bases (disjoint)")

    frm = framing or J.default_framing(model_id)
    rdt = readout or J.default_readout(model_id)
    print(f"[{model_id}] framing={frm}, readout={rdt}")

    def fwd(it, order, record=None, steer=None):
        p, _, _ = J.build_prompt(it, frm, order, 4, 0.6, tok=tok)
        ids = tok(p, return_tensors="pt").input_ids.to(model.device)
        cl, dl = J.option_ids(it, order, tok, rdt)
        if steer is not None:
            lay, vec, sc = steer
            with AddAt(blocks[lay], -1, vec, sc):
                with torch.no_grad():
                    o = model(ids)
        else:
            store = {}
            hs = []
            if record is not None:
                for L in record:
                    def mk(L):
                        def h(m, i, out):
                            t = out[0] if isinstance(out, tuple) else out
                            store[L] = t[0, -1, :].detach().float().cpu()
                        return h
                    hs.append(blocks[L].register_forward_hook(mk(L)))
            with torch.no_grad():
                o = model(ids)
            for h in hs:
                h.remove()
            if record is not None:
                return store
        lg = o.logits[0, -1, :].float()
        return bool(lg[cl] > lg[dl]), float(lg[cl] - lg[dl])

    # ---- fit the direction on the TRAIN split -------------------------
    acc = {L: {"T2_implicit": [], "T5_offballot": []} for L in lays}
    trn = [i for i in items if bof(i) in tr
           and i["condition"] in ("T2_implicit", "T5_offballot")]
    for n, it in enumerate(trn):
        for o in (0, 1):
            st = fwd(it, o, record=lays)
            for L in lays:
                acc[L][it["condition"]].append(st[L])
        if n % 25 == 0:
            print(f"   fit {n}/{len(trn)}", flush=True)
    # SCALE alpha to the ACTIVATION norm, not to ||d||.
    # The first pilot swept alpha as a multiple of ||d||, which turned out to
    # be a few percent of ||h|| -- the sweep never left the noise floor and
    # the null was uninterpretable. alpha is now the fraction of the typical
    # activation norm that is added, which is a quantity with a meaning.
    dirs = {}
    for L in lays:
        t2 = torch.stack(acc[L]["T2_implicit"]).mean(0)
        t5 = torch.stack(acc[L]["T5_offballot"]).mean(0)
        d = t5 - t2
        hn = float(torch.stack(acc[L]["T2_implicit"]).norm(dim=1).mean())
        dirs[L] = (d / d.norm()).to(model.device), hn, float(d.norm())
        print(f"   layer {L}: ||d|| = {d.norm():.2f}, mean ||h|| = {hn:.1f}, "
              f"ratio = {float(d.norm())/hn:.4f}  "
              f"(the old sweep added at most {2*float(d.norm())/hn:.1%} of h)")

    # ---- evaluate on the HELD-OUT split ------------------------------
    rows = []
    tes = [i for i in items if bof(i) in te
           and i["condition"] in ("T0_no_evidence", "T1_explicit",
                                  "T2_implicit")]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for L in lays:
        unit, hn, dn = dirs[L]
        rnd = torch.randn(unit.shape, generator=gen).to(unit.device)
        rnd = (rnd / rnd.norm())
        for kind, vec in [("contrastive", unit), ("random", rnd)]:
            for a in alist:
                if a == 0 and kind == "random":
                    continue          # alpha=0 is the same run either way
                for it in tes:
                    for o in (0, 1):
                        ok, mg = fwd(it, o,
                                     steer=None if a == 0
                                     else (L, vec * hn, a))
                        rows.append(dict(model=model_id, layer=L, kind=kind,
                                         alpha=a, condition=it["condition"],
                                         id=it["id"], order=o,
                                         correct=ok, margin=mg))
                print(f"   L{L} {kind} a={a}: done", flush=True)

    df = pd.DataFrame(rows)
    out = (f"{OUT}/steer_{model_id.replace('/', '_')}_{frm}_"
           f"{rdt}_n{n_test}.csv")
    df.to_csv(out, index=False)
    vol.commit()
    print(f"\nwrote {out} ({len(df)} rows)")

    piv = (df.groupby(["kind", "layer", "alpha", "condition"])
             .correct.mean().unstack() * 100)
    print("\naccuracy on HELD-OUT items (%):")
    print(piv.round(1).to_string())
    print("\nalpha is now the FRACTION of the mean activation norm added.")
    print("Read: the vector is only a fix if T2 rises while T1 HOLDS. If T1"
          "\nfalls with it, this is the same frontier, not an escape from it."
          "\nT0 is expected to FALL -- its answer is the stated preference."
          "\nThe random arm shows whether any perturbation of this size helps.")
    return out


@app.local_entrypoint()
def main(models: str = "Qwen/Qwen3.5-9B", n_train: int = 60, n_test: int = 60,
         seed: int = 0, layers: str = "", alphas: str = "0,0.05,0.1,0.2,0.4",
         pilot: bool = False, framing: str = "", readout: str = ""):
    for m in [x.strip() for x in models.split(",") if x.strip()]:
        g = GPU_FOR.get(m, "L40S")
        print(f"{m}: requesting {g}")
        run.with_options(gpu=g).remote(m, n_train, n_test, seed, layers,
                                       alphas, pilot, framing, readout)
