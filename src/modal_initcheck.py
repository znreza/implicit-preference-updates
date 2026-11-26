#!/usr/bin/env python3
"""Does the anchoring survive when the user never states the preference?

    modal run src/modal_initcheck.py --models "google/gemma-3-12b-it"

WHY THIS EXISTS
---------------
Every condition in the paper puts the standing preference in turn 1 as
something the user says, and the paper's explanation is about the weight that
first statement carries. A reviewer observed that a deployed assistant often
holds a preference it was never told, having written it into a memory of its
own, and that if there is no statement the explanation has nothing to attach
to.

On gpt-5.4-mini the answer was that the anchoring gets STRONGER. Moving the
preference out of turn 1 and into an assistant-authored memory note took T1
from 95.2% to 20.1%, which is the model preferring its own saved note over an
explicit in-conversation correction from the user. A result that large on one
model and one framing needs a second model before it can be reported.

WHY NOT modal_runner
--------------------
modal_runner carries its own copy of the rendering code, which preflight
compares against generate_v2 on every frame. Teaching it a second
initialisation would mean making the same change twice in two places that are
required to stay identical. This script calls generate_v2.render directly
instead, with the same `init` argument the API run used, so the two arms are
byte-identical in construction and only the model differs.
"""

import os

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.7.0", "transformers==5.16.1", "accelerate",
                 "numpy>=2.0", "pandas", "huggingface_hub", "sentencepiece",
                 "protobuf")
    .add_local_dir("src", "/root/src")
    .add_local_file("data/items_v2.json", "/root/data/items_v2.json")
)
app = modal.App("init-check")
vol = modal.Volume.from_name("jspace-v2-out", create_if_missing=True)
OUT, MIN = "/out", 60
SEC = [modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})]
GPU_FOR = {"google/gemma-3-12b-it": "L40S", "google/gemma-3-4b-it": "A10G",
           "google/gemma-3-27b-it": "A100-80GB", "Qwen/Qwen3.5-9B": "L40S"}
CONDS = ["T0_no_evidence", "T1_explicit", "T2_implicit", "T3_counterfact"]


@app.function(image=image, gpu="L40S", timeout=240 * MIN,
              volumes={OUT: vol}, secrets=SEC)
def run(model_id: str, init: str = "memory", n_per_cond: int = 120,
        seed: int = 0, ask: str = "question", max_new: int = 160):
    import json
    import random
    import sys
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, "/root/src")
    import pandas as pd
    import torch
    import transformers
    import generate_v2 as G
    from parsing import extract_answer, extract_answer_natural

    kw = dict(token=os.environ.get("HF_TOKEN") or None)
    tok = transformers.AutoTokenizer.from_pretrained(model_id, **kw)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", **kw).eval()

    raw = json.load(open("/root/data/items_v2.json"))
    sel = [i for i in raw
           if i["condition"] in CONDS and i["n_turns"] == 4
           and abs(i["event_pos"] - 0.6) < 1e-9
           and i.get("setup_frame", "requirement") == "requirement"]
    # sample BASE items so every condition sees the same underlying items
    import re as _re
    base = lambda i: _re.sub(r"_T\d[_a-z]*_t\d+_p\d+_v\d+$", "", i["id"])
    by = {}
    for i in sel:
        by.setdefault(base(i), {})[i["condition"]] = i
    full = sorted(b for b, m in by.items() if all(c in m for c in CONDS))
    random.Random(seed).shuffle(full)
    keep = full[:n_per_cond]
    items = [by[b][c] for b in keep for c in CONDS]
    print(f"[{model_id}] init={init} ask={ask}: {len(keep)} base items -> "
          f"{len(items)} prompts x 2 orders = {len(items) * 2} generations",
          flush=True)

    rows = []
    for n, it in enumerate(items):
        for order in (0, 1):
            prompt, _, opts, _ = G.render(it, order, ask, init)
            if isinstance(prompt, list):
                text = tok.apply_chat_template(prompt, tokenize=False,
                                               add_generation_prompt=True)
            else:
                text = prompt
            ids = tok(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**ids, max_new_tokens=max_new,
                                     do_sample=True, temperature=0.6,
                                     top_p=0.95, top_k=20,
                                     pad_token_id=tok.eos_token_id)
            reply = tok.decode(out[0][ids["input_ids"].shape[1]:],
                               skip_special_tokens=True)
            if ask == "natural":
                ans, how, _ = extract_answer_natural(reply, opts)
            else:
                ans, how = extract_answer(reply, opts)
            rows.append(dict(
                model=model_id, init=init, ask=ask, id=it["id"],
                condition=it["condition"], attribute=it["attribute"],
                event_force=it.get("event_force", ""), order=order,
                old=it["old"], new=it["new"], correct=it["correct"],
                distractor=it["distractor"], opt_a=opts[0], opt_b=opts[1],
                parsed=ans is not None, parse_method=how, picked=ans,
                is_correct=(ans == it["correct"]),
                picked_old=(ans == it["old"]), raw=reply[:4000]))
        if n % 40 == 0:
            print(f"   {n}/{len(items)}", flush=True)

    df = pd.DataFrame(rows)
    out_path = (f"{OUT}/initcheck_{model_id.replace('/', '_')}"
                f"_{init}_{ask}_n{n_per_cond}.csv")
    df.to_csv(out_path, index=False)
    vol.commit()
    print(f"\nwrote {out_path} ({len(df)} rows)")

    u = df[df.parsed]
    print(f"parsed {len(u)}/{len(df)} ({100 * len(u) / len(df):.1f}%)")
    print("\naccuracy, and the share naming the STANDING preference:")
    print(f"{'cond':4s} {'n':>4s} {'acc':>7s} {'names standing':>15s}")
    for c in CONDS:
        s = u[u.condition == c]
        if not len(s):
            continue
        print(f"{c.split('_')[0]:4s} {len(s):>4d} {100 * s.is_correct.mean():>6.1f}% "
              f"{100 * s.picked_old.mean():>14.1f}%")
    print("\nRead: T1 is the test. Its correct answer is the preference the "
          "user states\nIN the conversation, so a model that answers the "
          "standing preference there is\npreferring the initialisation over "
          "an explicit correction.")
    return out_path


@app.local_entrypoint()
def main(models: str = "google/gemma-3-12b-it", init: str = "memory",
         n_per_cond: int = 120, seed: int = 0, ask: str = "question",
         max_new: int = 160):
    for m in [x.strip() for x in models.split(",") if x.strip()]:
        g = GPU_FOR.get(m, "L40S")
        print(f"{m}: requesting {g}")
        run.with_options(gpu=g).remote(m, init, n_per_cond, seed, ask, max_new)
