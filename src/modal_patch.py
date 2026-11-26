#!/usr/bin/env python3
"""
Causal test of the transport claim: force the derived value forward.

    modal run src/modal_patch.py --models "Qwen/Qwen3.5-9B" --pilot

THE CLAIM BEING TESTED
----------------------
The lens says the event-implied value is built at the EVENT token at full
strength relative to being told, and that only ~7% of it survives to the
ANSWER token. That is a readout, and a readout is correlational. The causal
version of the claim is: if the missing component were present at the answer
token, the model would answer differently.

WHAT IS PATCHED, AND WHY THAT AND NOT THE WHOLE ACTIVATION
----------------------------------------------------------
Copying the entire evidence-position residual would inject everything living
at that position -- positional information, local syntax, the event's own
wording -- and any behaviour change would be uninterpretable. Instead we patch
the INFERENCE-SPECIFIC COMPONENT, which is the quantity the control already
validated:

    delta_i  =  h_ev[layer] (item i, real event)
              - h_ev[layer] (item i, MISMATCHED event)

Both prompts are identical apart from the event line, so delta is what the
right event adds at the event token, per item. We then add alpha * delta at
the ANSWER position and re-ask the ordinary T2 question.

This is deliberately NOT a deployable fix: delta is computed per item from
that item's own mismatched twin, which requires knowing the item. It is a
mechanism test. The deployable attempt was a contrastive steering vector and
it failed (see src/modal_steer.py); this asks a different question.

CONTROLS -- the point of the experiment is which of these differ
---------------------------------------------------------------
  self      the item's OWN delta                      -> the hypothesis
  shuffled  ANOTHER item's delta, norm preserved      -> does it need THIS
                                                         item's inference, or
                                                         just a delta-shaped
                                                         vector?
  random    norm-matched Gaussian                     -> does any perturbation
                                                         of this size help?
  alpha=0   unpatched                                 -> the baseline

If `self` beats `shuffled`, the transported component is item-specific and the
transport story is causal. If `self` and `shuffled` are equal, the effect is
generic and the story is not established.
"""

import os

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.7.0", "transformers==5.16.1", "accelerate",
                 "numpy>=2.0", "pandas", "huggingface_hub", "sentencepiece",
                 "protobuf")
    .add_local_dir("src", "/root/src")
    .add_local_file("data/items_v2_interp_ballot.json",
                    "/root/data/items_v2_interp_ballot.json")
)
app = modal.App("jspace-patch")
vol = modal.Volume.from_name("jspace-v2-out", create_if_missing=True)
OUT, MIN = "/out", 60
SEC = [modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})]
GPU_FOR = {"Qwen/Qwen3.5-9B": "L40S", "Qwen/Qwen3.5-4B": "A10G",
           "google/gemma-3-12b-it": "L40S"}


class AddAt:
    def __init__(self, block, pos, vec, scale):
        self.block, self.pos, self.vec, self.scale = block, pos, vec, scale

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
def run(model_id: str, n_test: int = 60, seed: int = 0, layers: str = "",
        alphas: str = "0,0.25,0.5,1.0,2.0", pilot: bool = False,
        framing: str = "", readout: str = ""):
    import re as _re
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
        n_test, alphas = 30, "0,0.5,1.0,2.0"
    kw = dict(token=os.environ.get("HF_TOKEN") or None)
    tok = transformers.AutoTokenizer.from_pretrained(model_id, **kw)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    blocks = J.decoder_blocks(model)
    nlay = len(blocks)
    lays = ([int(x) for x in layers.split(",")] if layers
            else [int(0.45 * nlay), int(0.60 * nlay), int(0.75 * nlay)])
    alist = [float(a) for a in alphas.split(",")]
    print(f"[{model_id}] {nlay} layers; patching into the answer position at "
          f"{lays}; alphas {alist}")

    items = J.load_items(n_test, seed, ["T2_implicit"], 4, 0.6, "requirement",
                         items_file="items_v2_interp_ballot.json")
    pool = J.load_items(0, seed, ["T2_implicit"], 4, 0.6, "requirement",
                        items_file="items_v2_interp_ballot.json")
    mism = {m["control_of"] if "control_of" in m else m["id"]: m
            for m in J.make_mismatch(items, pool, seed)}
    twin = {}
    for m in J.make_mismatch(items, pool, seed):
        twin[m["id"].replace("__mismatch", "")] = m
    print(f"[{model_id}] {len(items)} T2 items, {len(twin)} mismatched twins")

    frm = framing or J.default_framing(model_id)
    rdt = readout or J.default_readout(model_id)
    print(f"[{model_id}] framing={frm}, readout={rdt}")

    def prompt_of(it, order):
        return J.build_prompt(it, frm, order, 4, 0.6, tok=tok)

    def run_one(it, order, steer=None, want_ev=False):
        p, prefix, _ = prompt_of(it, order)
        ids = tok(p, return_tensors="pt").input_ids.to(model.device)
        ev_pos = len(tok(prefix).input_ids) - 1
        cl, dl = J.option_ids(it, order, tok, rdt)
        store = {}
        hs = []
        if want_ev:
            for L in lays:
                def mk(L):
                    def h(m, i, out):
                        t = out[0] if isinstance(out, tuple) else out
                        store[L] = t[0, ev_pos, :].detach().float()
                    return h
                hs.append(blocks[L].register_forward_hook(mk(L)))
        if steer is not None:
            L, vec, sc = steer
            with AddAt(blocks[L], -1, vec, sc):
                with torch.no_grad():
                    o = model(ids)
        else:
            with torch.no_grad():
                o = model(ids)
        for h in hs:
            h.remove()
        lg = o.logits[0, -1, :].float()
        res = (bool(lg[cl] > lg[dl]), float(lg[cl] - lg[dl]))
        return (res, store) if want_ev else res

    # ---- per-item delta: what the RIGHT event adds at the event token ----
    deltas = {}
    for n, it in enumerate(items):
        tw = twin.get(it["id"])
        if tw is None:
            continue
        for o in (0, 1):
            (_, _), hr = run_one(it, o, want_ev=True)
            (_, _), hm = run_one(tw, o, want_ev=True)
            for L in lays:
                deltas[(it["id"], o, L)] = (hr[L] - hm[L]).cpu()
        if n % 10 == 0:
            print(f"   delta {n}/{len(items)}", flush=True)
    nrm = {L: float(np.mean([v.norm() for (i, o, l), v in deltas.items()
                             if l == L])) for L in lays}
    print("   mean ||delta||: " + ", ".join(f"L{L} {nrm[L]:.2f}"
                                            for L in lays))

    # ---- patch and re-ask -------------------------------------------
    keys = sorted({k[0] for k in deltas})
    rot = {k: keys[(i + 1) % len(keys)] for i, k in enumerate(keys)}
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rows = []
    for L in lays:
        for arm in ("self", "shuffled", "random"):
            for a in alist:
                if a == 0 and arm != "self":
                    continue
                for it in items:
                    for o in (0, 1):
                        key = (it["id"], o, L)
                        if key not in deltas:
                            continue
                        if arm == "self":
                            v = deltas[key]
                        elif arm == "shuffled":
                            v = deltas.get((rot[it["id"]], o, L))
                            if v is None:
                                continue
                            v = v / v.norm() * deltas[key].norm()
                        else:
                            v = torch.randn(deltas[key].shape, generator=gen)
                            v = v / v.norm() * deltas[key].norm()
                        ok, mg = run_one(
                            it, o, steer=None if a == 0
                            else (L, v.to(model.device), a))
                        rows.append(dict(model=model_id, layer=L, arm=arm,
                                         alpha=a, id=it["id"], order=o,
                                         correct=ok, margin=mg))
                print(f"   L{L} {arm} a={a}: done", flush=True)

    df = pd.DataFrame(rows)
    out = (f"{OUT}/patch_{model_id.replace('/', '_')}_{frm}_"
           f"{rdt}_n{n_test}.csv")
    df.to_csv(out, index=False)
    vol.commit()
    print(f"\nwrote {out} ({len(df)} rows)")
    piv = df.groupby(["layer", "arm", "alpha"]).correct.mean().unstack() * 100
    print("\nT2 accuracy on held-out items (%), by layer x arm x alpha:")
    print(piv.round(1).to_string())
    print("\nRead: the transport claim is causal only if SELF beats SHUFFLED."
          "\nEqual means a delta-shaped vector suffices and the item's own"
          "\nderived value is doing no work.")
    return out


@app.local_entrypoint()
def main(models: str = "Qwen/Qwen3.5-9B", n_test: int = 60, seed: int = 0,
         layers: str = "", alphas: str = "0,0.25,0.5,1.0,2.0",
         pilot: bool = False, framing: str = "", readout: str = ""):
    for m in [x.strip() for x in models.split(",") if x.strip()]:
        g = GPU_FOR.get(m, "L40S")
        print(f"{m}: requesting {g}")
        run.with_options(gpu=g).remote(m, n_test, seed, layers, alphas,
                                       pilot, framing, readout)
