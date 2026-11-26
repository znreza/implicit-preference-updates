#!/usr/bin/env python3
"""
Top-k lens READOUT TOKENS per (layer, position), for the qualitative figures.

    modal run src/modal_lenstokens.py --models "google/gemma-3-12b-it"

WHY A SEPARATE RUNNER
---------------------
modal_jspace_v2 stores a scalar -- the margin between the two ballot options --
at exactly two positions. That is the right object for the statistics and the
wrong object for a figure a reviewer can read. This one throws away almost
nothing per cell: for every layer and every position in a window it records the
top-k tokens the lens decodes, with their probabilities, alongside the same
margin. The output is what lets us draw the R-lens-style grid, where each cell
shows the WORD the lens reads out and you watch the computation move through the
prompt rather than only through depth.

It measures nothing new. Every statistic in the paper comes from
modal_jspace_v2; this exists so the mechanism can be SEEN on named examples.
Nothing here is aggregated and nothing here is a result.

WHY GEMMA AND WHY nolabel
-------------------------
The figure only works if the readout is in WORDS. Qwen puts ~all of its answer-
position mass on the letters "A"/"B" (letter_mass 0.69-1.00), so its answer
column would read "A", "A", "B" -- true, and unreadable. Gemma under `nolabel`
puts 0.95-0.98 of its mass on the option words at the same position, so the
ladder spells out `driving` / `transit`. Same framing, same items, same lens as
the Gemma rows of the mechanism table, so the figure and the statistics are the
same measurement.

THREE CONDITIONS PER ITEM, AND WHY EACH IS NEEDED IN THE PICTURE
----------------------------------------------------------------
  T2_implicit   the event implies the new value and never names it
  T2_mismatch   the SAME item with an unrelated event -- the control, without
                which a word appearing at the event token proves nothing
  T5_offballot  the SAME item with the stated preference off the ballot; one
                word of the prompt differs from T2

MEMORY
------
lens.apply returns [n_positions, vocab] per layer. For gemma-3-12b that is
47 x P x 262144 floats, which is 22 GB if P is a whole prompt. Positions are
therefore chunked and reduced to top-k immediately; CHUNK=16 costs ~0.8 GB.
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
app = modal.App("jspace-lenstokens")
vol = modal.Volume.from_name("jspace-v2-out", create_if_missing=True)
OUT, MIN = "/out", 60
SEC = [modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})]

CHUNK = 16          # positions per lens.apply call; see MEMORY above
TOPK = 5


@app.function(image=image, gpu="L40S", timeout=90 * MIN,
              volumes={OUT: vol}, secrets=SEC)
def run(model_id: str = "google/gemma-3-12b-it", framing: str = "nolabel",
        lens_src: str = "neuronpedia", n_items: int = 6, seed: int = 0,
        ev_before: int = 28, ev_after: int = 3, ans_tail: int = 14,
        item_ids: str = "", tag_suffix: str = ""):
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
    if repo is None:
        raise SystemExit(f"no {lens_src} lens for {model_id}")
    lens = jlens.JacobianLens.from_pretrained(repo, filename=fn)
    print(f"[{model_id}] lens {lens_src} :: {fn}; "
          f"source layers {min(lens.source_layers)}-{max(lens.source_layers)} "
          f"({len(lens.source_layers)})", flush=True)

    # ---- items: T2, its own mismatched twin, and its own T5 -------------
    # load_items applies the same slice (n_turns, event_pos, setup_frame) and
    # the same seed as the statistical runs, so these are items from the
    # measured population and not hand-made ones.
    raw = json.load(open("/root/data/items_v2_interp_ballot.json"))
    by_id = {x["id"]: x for x in raw}
    # Every attribute has exactly three states, so each item has one THIRD
    # state that neither turn names and the event is not about. Recording it
    # lets the figures colour by A = log p(new) - log p(third), the promotion
    # readout of Appendix B. That matters for PUSH events, whose margin
    # (new minus old) is dragged negative because the event is a sentence
    # about the option it eliminates.
    states = {}
    for x in raw:
        states.setdefault(x["attribute"], set()).update(
            [x["old"], x["new"], x["correct"], x["distractor"]])
    # The same single-token gate the statistical runs apply. `mealprep`'s
    # option words are multi-token under the Gemma tokenizer, and taking their
    # first subtoken would silently score the wrong thing -- so the whole
    # attribute is excluded here exactly as it is there.
    def _multi(w):
        return len(tok.encode(" " + w, add_special_tokens=False)) != 1
    probe = J.load_items(0, seed, ["T2_implicit", "T5_offballot"], 4, 0.6,
                         "requirement",
                         items_file="items_v2_interp_ballot.json")
    drop = sorted({i["attribute"] for i in probe
                   if _multi(i["correct"]) or _multi(i["distractor"])})
    if drop:
        print(f"[{model_id}] excluded attributes {drop} (multi-token options)")
    if item_ids:
        # Named items, for the qualitative figures: the sampler cannot be
        # asked for a particular event, and the figures need events whose
        # meaning a reader can check (an injury that rules out cycling, a
        # hearing change that rules out calling). Each named id must still be
        # a T2 item from the same slice as the statistical runs -- it is
        # looked up in the same file, not constructed.
        want = [x.strip() for x in item_ids.split(",") if x.strip()]
        missing = [w for w in want if w not in by_id]
        if missing:
            raise SystemExit(f"unknown item ids: {missing}")
        t2 = [by_id[w] for w in want]
        bad = [t["id"] for t in t2 if t["condition"] != "T2_implicit"]
        if bad:
            raise SystemExit(f"not T2 items: {bad}")
    else:
        t2 = J.load_items(n_items, seed, ["T2_implicit"], 4, 0.6,
                          "requirement", exclude_attrs=drop,
                          items_file="items_v2_interp_ballot.json")
    pool = J.load_items(0, seed, ["T2_implicit"], 4, 0.6, "requirement",
                        exclude_attrs=drop,
                        items_file="items_v2_interp_ballot.json")
    twins = {m["id"].replace("__mismatch", ""): m
             for m in J.make_mismatch(t2, pool, seed)}

    jobs = []
    for it in t2:
        jobs.append(it)
        if it["id"] in twins:
            jobs.append(twins[it["id"]])
        t5 = by_id.get(it["id"].replace("_T2_implicit_", "_T5_offballot_"))
        if t5 is not None:
            jobs.append(t5)
    print(f"[{model_id}] {len(t2)} base items -> {len(jobs)} prompts "
          f"({sorted({j['condition'] for j in jobs})})", flush=True)

    rows, meta = [], []
    for n, it in enumerate(jobs):
        prompt, prefix, opts = J.build_prompt(it, framing, 0, 4, 0.6, tok=tok)
        if prompt is None:
            print(f"   skip {it['id']}: prompt did not build")
            continue
        ids = tok(prompt).input_ids
        seqlen = len(ids)
        ev_pos = len(tok(prefix).input_ids) - 1
        # Two windows. The event window is the run-up to and just past the last
        # token of the evidence turn; the answer window is the prompt tail.
        wins = {"evidence": list(range(max(0, ev_pos - ev_before),
                                       min(seqlen, ev_pos + ev_after + 1))),
                "answer": list(range(max(0, seqlen - ans_tail), seqlen))}
        c_id = tok.encode(" " + it["correct"], add_special_tokens=False)[0]
        d_id = tok.encode(" " + it["distractor"], add_special_tokens=False)[0]
        rest = states[it["attribute"]] - {it["old"], it["new"]}
        third = rest.pop() if len(rest) == 1 else None
        t_id = (tok.encode(" " + third, add_special_tokens=False)[0]
                if third else None)

        meta.append(dict(
            id=it["id"], condition=it["condition"], attribute=it["attribute"],
            name=it["name"], noun=it["noun"], old=it["old"], new=it["new"],
            correct=it["correct"], distractor=it["distractor"],
            setup_text=it["setup_text"], event_text=it["event_text"],
            donor_attribute=it.get("donor_attribute", ""),
            seqlen=seqlen, ev_pos=ev_pos,
            ev_token=tok.decode([ids[ev_pos]]),
            prompt_tail=prompt[-220:]))

        for wname, positions in wins.items():
            for s in range(0, len(positions), CHUNK):
                blk = positions[s:s + CHUNK]
                ll, ml, _ = lens.apply(model, prompt, positions=blk)
                for layer, lg in ll.items():
                    for pi, p in enumerate(blk):
                        v = lg[pi].float()
                        lp = torch.log_softmax(v, -1)
                        pr = lp.exp()
                        tv, ti = torch.topk(v, TOPK)
                        rec = dict(
                            model=model_id, id=it["id"],
                            condition=it["condition"], window=wname,
                            layer=int(layer), pos=int(p),
                            is_event_tok=int(p == ev_pos),
                            is_answer_tok=int(p == seqlen - 1),
                            tok=tok.decode([ids[p]]),
                            margin=float(lp[c_id] - lp[d_id]),
                            third=third or "",
                            lp_third=(float(lp[t_id]) if t_id is not None
                                      else float("nan")),
                            # promotion of the implied option against a
                            # topically neutral reference (Appendix B)
                            A=(float(lp[c_id] - lp[t_id])
                               if t_id is not None else float("nan")),
                            B=(float(lp[d_id] - lp[t_id])
                               if t_id is not None else float("nan")),
                            p_correct=float(pr[c_id]),
                            p_distractor=float(pr[d_id]),
                            rank_correct=int((v > v[c_id]).sum()),
                            rank_distractor=int((v > v[d_id]).sum()))
                        for k in range(TOPK):
                            rec[f"top{k+1}"] = tok.decode([int(ti[k])])
                            rec[f"p{k+1}"] = float(pr[int(ti[k])])
                        rows.append(rec)
                del ll, ml
                torch.cuda.empty_cache()
        print(f"   [{n+1}/{len(jobs)}] {it['id']} ({it['condition']}) "
              f"seqlen={seqlen} ev_pos={ev_pos} "
              f"ev_tok={tok.decode([ids[ev_pos]])!r}", flush=True)

    tag = f"{model_id.replace('/', '_')}_{framing}_{lens_src}{tag_suffix}"
    df = pd.DataFrame(rows)
    out = f"{OUT}/lenstok_{tag}.csv"
    df.to_csv(out, index=False)
    pd.DataFrame(meta).to_csv(f"{OUT}/lenstok_{tag}_meta.csv", index=False)
    vol.commit()
    print(f"\nwrote {out} ({len(df):,} rows) and the meta sidecar")

    # A readable preview of the answer ladder, so the run is checkable from
    # the log alone without downloading anything.
    for cond in ("T2_implicit", "T5_offballot"):
        s = df[(df.condition == cond) & (df.is_answer_tok == 1)
               & (df.id.str.startswith(df.id.iloc[0].split("_T")[0]))]
        if s.empty:
            continue
        print(f"\n--- {cond}: top-1 at the answer token, by layer ---")
        for _, r in s.sort_values("layer").iterrows():
            print(f"   L{r.layer:>2}  {r.top1!r:<18} p={r.p1:.3f}   "
                  f"margin {r.margin:+.2f}")
    return out


@app.local_entrypoint()
def main(models: str = "google/gemma-3-12b-it", framing: str = "nolabel",
         lens_src: str = "neuronpedia", n_items: int = 6, seed: int = 0,
         item_ids: str = "", tag_suffix: str = ""):
    for m in [x.strip() for x in models.split(",") if x.strip()]:
        g = J_GPU.get(m, "L40S")
        print(f"{m}: requesting {g}")
        run.with_options(gpu=g).remote(m, framing, lens_src, n_items, seed,
                                       28, 3, 14, item_ids, tag_suffix)


J_GPU = {"google/gemma-3-12b-it": "L40S", "google/gemma-3-4b-it": "A10G",
         "google/gemma-3-27b-it": "A100-80GB", "Qwen/Qwen3.5-9B": "L40S"}
