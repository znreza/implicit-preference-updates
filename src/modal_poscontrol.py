#!/usr/bin/env python3
"""
Positive control: can ANY direction at the answer position change the answer?

    modal run src/modal_poscontrol.py --models "Qwen/Qwen3.5-9B"

WHY THIS EXISTS
---------------
Two interventions came back null: a contrastive steering vector
(src/modal_steer.py) and patching the per-item inference component forward
(src/modal_patch.py). A null is only worth reporting if the apparatus could
have shown a positive. This supplies that, by steering along a direction that
is guaranteed by construction to raise the margin we measure.

THE DIRECTION
-------------
The lens reads out lens_l(h) = unembed(J_l @ h). The derivative of
logit(correct) - logit(distractor) with respect to the residual at layer l is
therefore, up to the final norm,

    v_l  =  J_l^T (U[correct] - U[distractor])  =  (W[c] - W[d]) @ J_l

with W the lm_head weight. This is the steepest-ascent direction for exactly
the quantity the paper reports, so if adding it does not move the answer,
nothing added at this position will, and both nulls are about the position
rather than about the vector.

THIS IS A HINT AND IS NOT A FIX
-------------------------------
v_l is built from the correct answer's unembedding row. It cannot be computed
without knowing the answer, so it can never ship. It is reported ONLY as the
apparatus check that licenses the two negatives. Do not quote its accuracy as
an intervention result.
"""

import os

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.7.0", "transformers>=5.5", "accelerate",
                 "numpy>=2.0", "pandas", "huggingface_hub", "sentencepiece",
                 "protobuf")
    .run_commands(
        "git clone --depth 1 https://github.com/anthropics/jacobian-lens /opt/jlens",
        "pip install -e /opt/jlens")
    .add_local_dir("src", "/root/src")
    .add_local_file("data/items_v2_interp_ballot.json",
                    "/root/data/items_v2_interp_ballot.json")
)
app = modal.App("jspace-poscontrol")
vol = modal.Volume.from_name("jspace-v2-out", create_if_missing=True)
OUT, MIN = "/out", 60
SEC = [modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})]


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


@app.function(image=image, gpu="L40S", timeout=120 * MIN,
              volumes={OUT: vol}, secrets=SEC)
def run(model_id: str = "Qwen/Qwen3.5-9B", n_test: int = 30, seed: int = 0,
        lens_src: str = "cb-r", alphas: str = "0,0.05,0.1,0.2,0.4",
        framing: str = "", readout: str = ""):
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
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    blocks = J.decoder_blocks(model)
    nlay = len(blocks)
    repo, fn = J.resolve_lens(model_id, lens_src)
    lens = jlens.JacobianLens.from_pretrained(repo, filename=fn)
    print(f"[{model_id}] {nlay} layers; lens {lens_src} :: {fn}")

    # Gemma-3 ties its embeddings, so go through get_output_embeddings()
    # rather than assuming a standalone lm_head module exists.
    W = J.output_embeddings(model)
    frm = framing or J.default_framing(model_id)
    rdt = readout or J.default_readout(model_id)
    lays = [L for L in (int(.45 * nlay), int(.60 * nlay), int(.75 * nlay))
            if L in lens.source_layers]
    alist = [float(a) for a in alphas.split(",")]
    print(f"   framing={frm}, readout={rdt}; steering at {lays}; "
          f"alphas (fraction of ||h||) {alist}")

    items = J.load_items(n_test, seed, ["T2_implicit"], 4, 0.6, "requirement",
                         items_file="items_v2_interp_ballot.json")

    # The steepest-ascent direction for the margin at layer L is
    # v = J_L^T (U[correct] - U[distractor]). Under the LETTER readout only the
    # letter identity varies, so two vectors per layer suffice. Under the WORD
    # readout the token pair is the item's own option words, so the direction
    # is per option-pair -- cached on (layer, correct_id, distractor_id) rather
    # than recomputed per item, since many items share an attribute's pair.
    Jm = {L: lens.jacobians[L].to(model.device).float() for L in lays}
    print("   d_model=" + str(Jm[lays[0]].shape[0]))
    _vec = {}

    def direction(L, cl, dl):
        k = (L, int(cl), int(dl))
        if k not in _vec:
            u = W[cl].float() - W[dl].float()
            v = u @ Jm[L]
            _vec[k] = v / v.norm()
        return _vec[k]

    def one(it, order, steer=None, want_h=False):
        p, _, _ = J.build_prompt(it, frm, order, 4, 0.6, tok=tok)
        ids = tok(p, return_tensors="pt").input_ids.to(model.device)
        cl, dl = J.option_ids(it, order, tok, rdt)
        store = {}
        hs = []
        if want_h:
            for L in lays:
                def mk(L):
                    def h(m, i, out):
                        t = out[0] if isinstance(out, tuple) else out
                        store[L] = float(t[0, -1, :].float().norm())
                    return h
                hs.append(blocks[L].register_forward_hook(mk(L)))
        if steer is not None:
            L, v, sc = steer
            with AddAt(blocks[L], -1, v, sc):
                with torch.no_grad():
                    o = model(ids)
        else:
            with torch.no_grad():
                o = model(ids)
        for h in hs:
            h.remove()
        lg = o.logits[0, -1, :].float()
        r = (bool(lg[cl] > lg[dl]), float(lg[cl] - lg[dl]))
        return (r, store) if want_h else r

    # mean ||h|| so alpha is a fraction of the activation, as in the steering run
    hn = {L: [] for L in lays}
    for it in items[:10]:
        for o in (0, 1):
            _, st = one(it, o, want_h=True)
            for L in lays:
                hn[L].append(st[L])
    hn = {L: float(sum(v) / len(v)) for L, v in hn.items()}
    print("   mean ||h||: " + ", ".join(f"L{L} {hn[L]:.1f}" for L in lays))

    rows = []
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for L in lays:
        for arm in ("lens", "random"):
            for a in alist:
                if a == 0 and arm == "random":
                    continue
                for it in items:
                    for o in (0, 1):
                        cl, dl = J.option_ids(it, o, tok, rdt)
                        if arm == "lens":
                            v = direction(L, cl, dl)
                        else:
                            r = torch.randn(Jm[L].shape[0], generator=gen)
                            v = (r / r.norm()).to(model.device)
                        ok, mg = one(it, o, steer=None if a == 0
                                     else (L, v * hn[L], a))
                        rows.append(dict(model=model_id, layer=L, arm=arm,
                                         alpha=a, id=it["id"], order=o,
                                         correct=ok, margin=mg))
                print(f"   L{L} {arm} a={a}: done", flush=True)

    df = pd.DataFrame(rows)
    out = (f"{OUT}/poscontrol_{model_id.replace('/', '_')}_"
           f"{frm}_{rdt}.csv")
    df.to_csv(out, index=False)
    vol.commit()
    print(f"\nwrote {out} ({len(df)} rows)")
    print("\nT2 accuracy (%), by layer x arm x alpha:")
    print((df.groupby(["layer", "arm", "alpha"]).correct.mean()
             .unstack() * 100).round(1).to_string())
    print("\nmean margin logp(correct)-logp(distractor):")
    print(df.groupby(["layer", "arm", "alpha"]).margin.mean()
            .unstack().round(2).to_string())
    print("\nRead: if the LENS arm moves accuracy and the random arm does not,"
          "\nthe apparatus can change the answer and the two nulls are about"
          "\nthe vectors, not the method. If the lens arm is ALSO flat, the"
          "\nanswer position simply cannot be moved this way, which is a"
          "\nstronger and more interesting negative.")
    return out


GPU_FOR = {"Qwen/Qwen3.5-9B": "L40S", "Qwen/Qwen3.5-4B": "A10G",
           "google/gemma-3-12b-it": "L40S", "google/gemma-3-27b-it": "A100-80GB",
           "google/gemma-3-4b-it": "A10G"}


@app.local_entrypoint()
def main(models: str = "Qwen/Qwen3.5-9B", n_test: int = 30, seed: int = 0,
         lens_src: str = "cb-r", alphas: str = "0,0.05,0.1,0.2,0.4",
         framing: str = "", readout: str = ""):
    for m in [x.strip() for x in models.split(",") if x.strip()]:
        g = GPU_FOR.get(m, "L40S")
        print(f"{m}: requesting {g}")
        run.with_options(gpu=g).remote(m, n_test, seed, lens_src, alphas,
                                       framing, readout)
