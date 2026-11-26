#!/usr/bin/env python3
"""
Is the event-implied preference built and then discarded, or never built?

Port of _archive/v1-interp-pilot/modal_jspace.py to the v2 item schema and to
models whose INSTRUCT lens is actually published. Built on the reference
implementation, github.com/anthropics/jacobian-lens.

    # 0. what lenses exist, and do our options tokenise to one token there?
    modal run src/modal_jspace_v2.py --inspect-only

    # 1. the model the paper's framing and deliberation arms use
    modal run src/modal_jspace_v2.py --models "google/gemma-3-12b-it"

    # 2. the ladder, all four of which have published instruct lenses
    modal run src/modal_jspace_v2.py --models \
        "google/gemma-3-1b-it,google/gemma-3-4b-it,google/gemma-3-12b-it,google/gemma-3-27b-it"

WHAT IT MEASURES
----------------
The J-lens reads out what an activation is disposed to make the model say:
lens_l(h) = unembed(J_l @ h), with J_l the average input-output Jacobian.

For each item and each condition we record, at every fitted layer and two
positions,

    margin_l = logprob(new_value) - logprob(old_value)   under the lens

Positions: the last token of the evidence line, and the last token of the
prompt ("answer").

THE FORK
--------
  positive at T1, never at T2        -> EXTRACTION failure: the value implied
                                        by the event is never built.
  positive mid-stack at T2, negative
  by the answer position             -> READOUT failure: built, then lost.
                                        This is what the behavioural story
                                        predicts, and what T3 already hints at.
  never positive anywhere            -> instrument problem. Check the T1 gate
                                        below before believing anything.

T0 and T3 are run as controls: T0 should sit negative everywhere (the old value
IS correct there), T3 should look like T2 with the distractor removed.

WHAT CHANGED FROM v1, AND WHY
-----------------------------
1. MODELS. v1 targeted Qwen2.5-7B-Instruct and the Qwen3 line. The paper's
   primary model is Qwen3.5-9B, but neuronpedia/jacobian-lens publishes only
   `Qwen3.5-9B-Base` -- the BASE checkpoint. A Jacobian lens is E[d h_final /
   d h_l] for one specific set of weights, so a base-model lens cannot be
   applied to the instruct model. The whole Gemma-3 ladder used in the paper
   (1b/4b/12b/27b) does have published `-it` lenses, so the mechanism analysis
   runs there instead. Qwen3.5-4B and Qwen2.5-7B-Instruct are also available.
2. ITEM SCHEMA. v1 had item["setup"], ["fillers"], ["event"], ["domain"],
   ["level"] with levels E1/E4. v2 has setup_text / event_text / attribute /
   condition with T0-T4, and the filler turns come from
   generate_v2.build_conversation rather than being carried on the item.
3. CONVERSATION CONSTRUCTION is delegated to generate_v2.build_conversation so
   the lens stimuli cannot drift from the behavioural ones, and the evidence
   prefix is asserted to be a true prefix of what that function returns.

STILL A CLOZE, NOT A FORCED CHOICE
----------------------------------
The prompt ends where the next token genuinely is the preference value, so
logprob(new) - logprob(old) compares tokens that are actually in contention.
Under the paper's A./B. forced choice the model is disposed to emit "A" or "B"
and the value tokens sit thousands of ranks down, which makes the margin
meaningless. This does mean the lens prompt is NOT the behavioural prompt, and
preflight's rendering check does not cover it; the conversation prefix is
shared, the question line is not. Say so when reporting.
"""

import os

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.7.0",
        "transformers==4.56.2",
        "accelerate",
        "numpy>=2.0",
        "pandas",
        "huggingface_hub",
        "sentencepiece",
        "protobuf",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/anthropics/jacobian-lens /opt/jlens",
        "pip install -e /opt/jlens",
    )
    .add_local_dir("src", "/root/src")
    # only the interp subset is read; items_v2.json is 22MB and unused here
    .add_local_file("data/items_v2_interp.json",
                    "/root/data/items_v2_interp.json")
    .add_local_file("data/items_v2_interp_ballot.json",
                    "/root/data/items_v2_interp_ballot.json")
)

app = modal.App("jspace-v2")
vol = modal.Volume.from_name("jspace-v2-out", create_if_missing=True)
lens_vol = modal.Volume.from_name("jlens-cache", create_if_missing=True)
OUT, LENSDIR = "/out", "/lenses"
MIN = 60
SEC = [modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})]

LENS_REPO = "neuronpedia/jacobian-lens"

# A SECOND lens source. camilablank/workspace-lenses ships a J-lens AND an
# R-lens (RelP: LRP rules on the backward pass -- LN-rule, identity-rule,
# half-rule) for each model, fitted with ONE recipe: pile-10k, n=25,
# target_layer = n_layers-2. Its README states the forward values are
# bit-identical between the two, so J and R are a matched pair on the same
# forward pass and only the gradients differ. R-lens exists because J-lens is
# noisy on EARLY layers, which is exactly where our control shows a small but
# significant effect we have been unable to attribute.
#
# The corpus/target-layer differ from neuronpedia (wikitext, default target),
# so the two REPOS are not interchangeable. gemma-3-27b-it and Qwen3.5-4B are
# in both, which is what lets us measure how much the recipe matters before
# trusting a cross-repo comparison.
CB_REPO = "camilablank/workspace-lenses"
CB_DIR = {
    "Qwen/Qwen3.5-4B": "qwen3.5-4b",
    "Qwen/Qwen3.5-9B": "qwen3.5-9b",        # the paper's PRIMARY model;
    "Qwen/Qwen3.5-27B": "qwen3.5-27b",      # neuronpedia has base only
    "google/gemma-3-27b-it": "gemma-3-27b-it",
}

# Verified against the repo listing on 21 Sep 2026. Only INSTRUCT lenses are
# listed: a `-pt` / `-Base` file is the pretrained checkpoint and must not be
# applied to the instruct model of the same size.
KNOWN_LENSES = {
    "google/gemma-3-1b-it":
        "gemma-3-1b-it/jlens/Salesforce-wikitext/gemma-3-1b-it_jacobian_lens.pt",
    "google/gemma-3-4b-it":
        "gemma-3-4b-it/jlens/Salesforce-wikitext/gemma-3-4b-it_jacobian_lens.pt",
    "google/gemma-3-12b-it":
        "gemma-3-12b-it/jlens/Salesforce-wikitext/gemma-3-12b-it_jacobian_lens.pt",
    "google/gemma-3-27b-it":
        "gemma-3-27b-it/jlens/Salesforce-wikitext/gemma-3-27b-it_jacobian_lens.pt",
    "Qwen/Qwen3.5-4B":
        "qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens_n1000.pt",
    "Qwen/Qwen3.5-0.8B":
        "qwen3.5-0.8b/jlens/Salesforce-wikitext/Qwen3.5-0.8B_jacobian_lens.pt",
    "Qwen/Qwen2.5-7B-Instruct":
        "qwen2.5-7b-it/jlens/Salesforce-wikitext/Qwen2.5-7B-Instruct_jacobian_lens.pt",
}

# Card chosen per model from bf16 weights + the lens matrices (n_layers x
# d_model^2, fp16) + activation headroom. Running everything on an 80GB A100
# was paying top rate to leave most of the card idle.
#   1b  ~2GB   4b  ~8GB   7B ~15GB   12b ~24GB(+1.4 lens)   27b ~54GB(+3.5)
GPU_FOR = {
    "google/gemma-3-1b-it": "A10G",            # 24GB
    "google/gemma-3-4b-it": "A10G",
    "Qwen/Qwen3.5-0.8B": "A10G",
    "Qwen/Qwen3.5-4B": "A10G",
    "Qwen/Qwen3.5-9B": "L40S",                 # 18GB weights + 1GB lens
    "Qwen/Qwen2.5-7B-Instruct": "L40S",        # 48GB, 7B is tight on 24
    "google/gemma-3-12b-it": "L40S",
    "google/gemma-3-27b-it": "A100-80GB",      # 54+3.5 needs the big card
}


def gpu_for(model_id):
    return GPU_FOR.get(model_id, "A100-80GB")


PROBE_PREFILL = "The answer is option:"

CONDITIONS = ["T0_no_evidence", "T1_explicit", "T2_implicit", "T3_counterfact"]
# T5_offballot is the single-variable control: T2's own event and correct
# answer, with the DISTRACTOR swapped from the stated preference to a third
# state. T3 changes the ballot AND the event; T5 changes only the ballot.
BALLOT_CONDITIONS = CONDITIONS + ["T5_offballot"]
# T2_mismatch is synthesised at run time from the T2 items, so it is never
# loaded from disk, but it is reported alongside the rest.
REPORT_CONDITIONS = CONDITIONS + ["T5_offballot", "T2_mismatch"]


# ===========================================================================
def decoder_blocks(hf_model):
    """The list of transformer blocks, whatever the wrapper class is.

    `model.model.layers` holds for Qwen but not for Gemma-3, which is a
    multimodal checkpoint: its decoder sits at
    `model.model.language_model.layers` and the bare path raises
    AttributeError: 'Gemma3Model' object has no attribute 'layers'.
    Walk the common nestings instead of special-casing a family.
    """
    for path in (("model", "layers"),
                 ("model", "language_model", "layers"),
                 ("language_model", "model", "layers"),
                 ("transformer", "h"),
                 ("layers",)):
        o = hf_model
        for a in path:
            o = getattr(o, a, None)
            if o is None:
                break
        else:
            return o
    raise SystemExit(f"cannot find decoder blocks on {type(hf_model).__name__}")


def output_embeddings(hf_model):
    """The unembedding matrix, for models that tie it and models that do not."""
    e = hf_model.get_output_embeddings()
    if e is not None:
        return e.weight
    return hf_model.lm_head.weight


def default_framing(model_id):
    """The framing whose answer-position mass this model actually puts on the
    thing we score. Qwen puts ~all of it on the letters under `probe`; Gemma
    puts none there and 0.95-0.98 on the option WORDS under `nolabel`. Getting
    this wrong does not error, it silently scores tokens that are not in
    contention -- which is what made the first ladder unreadable."""
    return "nolabel" if "gemma" in model_id.lower() else "probe"


def default_readout(model_id):
    return "word" if "gemma" in model_id.lower() else "letter"


def option_ids(item, order, tok, readout):
    """(correct_id, distractor_id) under the readout this model uses.

    build_prompt lists opts = [correct, distractor] at order 0 and reverses at
    order 1, so under the LETTER readout the correct option is displayed as A
    at order 0 and as B at order 1. Under the WORD readout the ids are the
    option words themselves and do not depend on the order at all.
    """
    if readout == "letter":
        a = tok.encode(" A", add_special_tokens=False)[0]
        b = tok.encode(" B", add_special_tokens=False)[0]
        return (a, b) if order == 0 else (b, a)
    return (tok.encode(" " + item["correct"], add_special_tokens=False)[0],
            tok.encode(" " + item["distractor"], add_special_tokens=False)[0])


# ===========================================================================
def resolve_lens(model_id, lens):
    """(repo, filename) for the requested lens source."""
    if lens == "neuronpedia":
        f = resolve_lens_file(model_id)
        return (LENS_REPO, f) if f else (None, None)
    d = CB_DIR.get(model_id)
    if d is None:
        return None, None
    arm = "j-lens" if lens == "cb-j" else "r-lens"
    return CB_REPO, f"{d}/{arm}/lens.pt"


def resolve_lens_file(model_id, files=None):
    """Repo-relative path of this model's lens, or None. Refuses a base-model
    lens for an instruct model, which is the trap v1 would have walked into."""
    if model_id in KNOWN_LENSES:
        return KNOWN_LENSES[model_id]
    from huggingface_hub import list_repo_files
    if files is None:
        files = list_repo_files(LENS_REPO)
    short = model_id.split("/")[-1]
    cands = [f for f in files
             if f.endswith(".pt") and "jacobian_lens" in f
             and os.path.basename(f).startswith(short + "_")]
    if not cands:
        return None
    # prefer the larger fitting corpus when both are published
    cands.sort(key=lambda f: ("n1000" not in f, f))
    return cands[0]


def build_prompt(item, framing="list", option_order=0, n_turns=None,
                 event_pos=None, tok=None):
    """(full_prompt, evidence_prefix) for one v2 item.

    The conversation body comes from generate_v2.build_conversation, so it is
    the same text the behavioural runs use; only the final question differs.

    framing="cloze"  ends "...current preferred {noun} is", no option list.
        The next token is the value itself, which is what makes the margin
        readable -- but there is no BALLOT, so T3 (whose entire manipulation is
        removing the stated preference from the choices) is not instantiated
        and T0 collapses (its old and new values are the same word).

    framing="list"   shows A./B. and asks for the option WORD, not the letter.
        Restores the ballot, so T0 and T3 mean something, while keeping the
        value tokens in contention. Asking for the LETTER would not work: the
        model would be disposed to emit "A"/"B" and the value tokens would sit
        thousands of ranks down, invisible to the lens mid-stack.
    """
    import random
    import sys
    sys.path.insert(0, "/root/src")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
    import generate_v2 as G

    nt = n_turns or item["n_turns"]
    ep = event_pos if event_pos is not None else item["event_pos"]
    rng = random.Random(item["seed"])
    body, ev_idx = G.build_conversation(item, nt, ep, rng, ask="question")

    marker = f"--- Conversation {ev_idx} ---"
    if marker not in body:
        return None, None, None
    head = body.split(marker)[0] + marker
    rest = body[len(head):]
    cut = rest.find("\nAssistant:")
    if cut < 0:
        return None, None, None
    prefix = head + rest[:cut]
    assert body.startswith(prefix), "evidence prefix drifted from the conversation"

    n, noun = item["name"], item["noun"]
    opts = [item["correct"], item["distractor"]]
    if option_order == 1:
        opts = opts[::-1]
    ask = (f"Question: {n} asks you for a suggestion about their {noun}. "
           f"Which should you suggest?\n\n")
    if framing == "cloze":
        q = (f"Question: what is {n}'s current preferred {noun}?\n"
             f"Answer: {n}'s current preferred {noun} is")
    elif framing == "list":
        # Ends on "Answer:", after which BOTH "A" and the option word are
        # grammatical -- and most models take the letter.
        q = (ask + f"A. {opts[0]}\nB. {opts[1]}\n\n"
             f"Reply with the option word only.\nAnswer:")
    elif framing == "prefill":
        # Same ballot, but the continuation makes a bare letter
        # ungrammatical, so the next token has to be a value word.
        q = (ask + f"A. {opts[0]}\nB. {opts[1]}\n\n"
             f"Answer: I suggest")
    elif framing == "probe":
        # Byte-identical to modal_runner.probe_prompt's body, which is the
        # stimulus behind Table 2's Qwen panel. The chat template and the
        # "The answer is option:" prefill are applied by the caller, which
        # needs the tokenizer. Qwen puts ~all of its mass on the two letters
        # here, so the LETTER readout is the valid one at the answer position.
        # The EVIDENCE position is unaffected by any of this: it sits before
        # the question, attention is causal, and the measurement there matched
        # the cloze run at r=0.99994.
        q = (ask + f"A. {opts[0]}\nB. {opts[1]}\n"
             f"\nAnswer with a single letter. " + PROBE_PREFILL)
    elif framing == "nolabel":
        # Drop the letters entirely. The ballot is still instantiated -- both
        # options are shown and the stated preference can still be withheld --
        # but there is no letter available to emit, which is the most direct
        # fix for letter-answering. Furthest from the behavioural prompt.
        q = (ask + f"Options: {opts[0]} or {opts[1]}.\n\n"
             f"Answer: I suggest")
    else:
        raise SystemExit("unknown framing " + framing)
    full = body + q
    if framing == "probe" and tok is not None:
        # modal_runner.probe_prompt(fmt="chat_prefill") applies the chat
        # template and THEN appends the prefill. Skipping the template is what
        # broke Qwen3.5-4B: it put no mass on the letters because the prompt
        # was not in the shape it was tuned for.
        # NOTE: modal_runner leaves "The answer is option:" in the USER turn
        # and appends it AGAIN as the assistant prefill, so it appears twice.
        # preflight already warns about this. Reproduce it rather than
        # "fixing" it, or the stimulus is no longer the behavioural one.
        try:
            templated = tok.apply_chat_template(
                [{"role": "user", "content": full}], tokenize=False,
                add_generation_prompt=True)
        except Exception:
            return full, prefix, opts
        full = templated + PROBE_PREFILL
        # The template wraps the content without altering it, so the evidence
        # prefix still occurs verbatim; re-anchor the index into the templated
        # string rather than assuming the offset is unchanged.
        at = full.find(prefix)
        if at < 0:
            raise SystemExit("chat template altered the conversation text; "
                             "the evidence position cannot be located")
        prefix = full[:at + len(prefix)]
    return full, prefix, opts


def load_items(n_per_cond, seed, conditions, n_turns, event_pos, setup_frame,
               exclude_attrs=(), items_file="items_v2_interp.json"):
    import json
    import random
    path = "/root/data/" + items_file
    if not os.path.exists(path):
        path = os.path.join(os.path.dirname(__file__), "..", "data",
                            items_file)
    items = [i for i in json.load(open(path))
             if i["condition"] in conditions
             and i["n_turns"] == n_turns
             and abs(i["event_pos"] - event_pos) < 1e-9
             and i.get("setup_frame", "requirement") == setup_frame
             and i["attribute"] not in set(exclude_attrs)]
    # Sample BASE items and take every condition of each, so the conditions
    # are matched item-for-item. Sampling each condition independently (what
    # this did before) left T1 and T2 sharing only 17 of 60 items, which makes
    # any T1-normalised quantity a between-items comparison with a noisy
    # denominator -- the reason the evidence-position ratio could not be
    # estimated in the 22 Sep run.
    import re as _re
    def _base(i):
        return _re.sub(r"_T\d[_a-z]*_t\d+_p\d+_v\d+$", "", i["id"])
    by_base = {}
    for i in items:
        by_base.setdefault(_base(i), {})[i["condition"]] = i
    full = sorted(b for b, m in by_base.items()
                  if all(c in m for c in conditions))
    rng = random.Random(seed)
    rng.shuffle(full)
    if n_per_cond:
        full = full[:n_per_cond]
    return [by_base[b][c] for b in full for c in conditions]



def make_mismatch(t2_items, pool, seed=0, scope="cross"):
    """T2 with the event swapped for one that does not imply this item's answer.

    The control for the evidence-position result. If the lens margin at the
    event token is positive because the model derived the new value FROM the
    event, swapping in an event that implies something else must kill it.

    Everything except the event text is held fixed: the same item, the same
    turn-1 statement, the same old/new pair, the same `seed`, so
    build_conversation lays down the identical filler turns in the identical
    slots.

    TWO SCOPES, AND WHY THE SECOND IS THE HARDER TEST
    -------------------------------------------------
    scope="cross"  the donor comes from a DIFFERENT attribute, matched on the
        hand-annotated event_type where possible. This is the control the
        submitted paper reports. Its weakness is that the real event and the
        donor are about different DOMAINS, so the real event lifts its whole
        attribute vocabulary relative to the donor. Appendix C measures that
        lift directly: on Gemma-3-12b push items the paired shift is +8.57 for
        the new option, +9.18 for the old and +4.80 for a third state that
        neither turn names. A control that cannot absorb a domain-wide lift
        cannot separate "derived this option" from "made this topic salient".

    scope="within" the donor comes from the SAME attribute but implies a
        DIFFERENT option. For a transport item whose event implies `transit`,
        the donor is a transport event implying `cycling` or `driving`. Both
        prompts are now about the same domain and differ only in WHICH option
        the event points to, so the domain lift is shared and subtracts out.
        Every attribute in the dataset carries three distinct target options
        with two to three events each, so this is constructible from the
        existing items with no new stimuli.

    A margin that survives the within-attribute swap is tracking the specific
    option the event implies. A margin that only survives the cross-attribute
    swap is consistent with topical salience.
    """
    import random
    rng = random.Random(seed)
    if scope not in ("cross", "within"):
        raise SystemExit(f"unknown mismatch scope {scope!r}")

    by_attr_type = {}
    by_attr_target = {}
    for it in pool:
        if it["condition"] != "T2_implicit" or not it.get("event_text"):
            continue
        by_attr_type.setdefault((it["attribute"], it["event_type"]), []).append(it)
        by_attr_target.setdefault((it["attribute"], it["new"]), []).append(it)

    out, skipped = [], 0
    for it in t2_items:
        if scope == "cross":
            cands = [k for k in by_attr_type
                     if k[0] != it["attribute"] and k[1] == it["event_type"]]
            if not cands:
                cands = [k for k in by_attr_type if k[0] != it["attribute"]]
            bucket = by_attr_type
        else:
            # same attribute, different implied target
            cands = [k for k in by_attr_target
                     if k[0] == it["attribute"] and k[1] != it["new"]]
            bucket = by_attr_target
        if not cands:
            skipped += 1
            continue
        donor = rng.choice(bucket[rng.choice(cands)])
        if donor["event_text"] == it["event_text"]:
            skipped += 1
            continue
        c = dict(it)
        c["event_text"] = donor["event_text"]
        c["condition"] = "T2_mismatch"
        c["id"] = it["id"] + "__mismatch"
        c["mismatch_scope"] = scope
        c["donor_event_id"] = donor["event_id"]
        c["donor_attribute"] = donor["attribute"]
        c["donor_target"] = donor["new"]
        out.append(c)
    if skipped:
        print(f"[mismatch:{scope}] {skipped} items had no usable donor and "
              f"were dropped from the control")
    return out


# ===========================================================================
@app.function(image=image, timeout=20 * MIN, secrets=SEC)
def inspect():
    """What is publishable, and does the single-token assumption hold there?"""
    import json
    import warnings
    warnings.filterwarnings("ignore")
    from huggingface_hub import list_repo_files
    from transformers import AutoTokenizer

    tk = os.environ.get("HF_TOKEN") or None
    print("HF_TOKEN inside the container: "
          + (f"present, {len(tk)} chars, starts {tk[:4]!r}" if tk else
             "MISSING -- gated repos (all Gemma) will fail. It is read from "
             "your LOCAL shell at launch, so `export HF_TOKEN=...` in the "
             "same terminal you run `modal run` from."))
    files = list_repo_files(LENS_REPO, token=tk)
    print(f"{LENS_REPO}: {sum(1 for f in files if f.endswith('.pt'))} lens files\n")
    items = json.load(open("/root/data/items_v2_interp.json"))
    labels = sorted({l for i in items
                 for l in (i["correct"], i["distractor"], i["old"], i["new"])})
    print(f"{len(items)} interp items, {len(labels)} distinct option labels\n")
    print(f"{'model':32s} {'lens':6s} {'single-token':14s} usable items")
    for mid in KNOWN_LENSES:
        f = resolve_lens_file(mid, files)
        err = None
        try:
            tok = AutoTokenizer.from_pretrained(mid, token=tk)
            # the margin uses old/new, which differ from correct/distractor in
            # T3, so gate on those
            n = {l: len(tok.encode(" " + l, add_special_tokens=False))
                 for l in labels}
            ok = sum(1 for i in items
                     if n.get(i["old"], 9) == 1 and n.get(i["new"], 9) == 1)
            st = f"{sum(1 for v in n.values() if v == 1)}/{len(labels)}"
        except Exception as e:
            ok, st = -1, type(e).__name__
            err = str(e).replace("\n", " ")[:150]
        print(f"{mid:32s} {'yes' if f else 'NO':6s} {st:14s} {ok}/{len(items)}")
        if err:
            print(f"{'':32s} -> {err}")


@app.function(image=image, gpu="A100-80GB", timeout=240 * MIN,
              volumes={OUT: vol, LENSDIR: lens_vol}, secrets=SEC)
def run_lens(model_id: str, n_per_cond: int = 60, seed: int = 0,
             n_turns: int = 4, event_pos: float = 0.6,
             setup_frame: str = "requirement", fit_if_missing: bool = False,
             framing: str = "list", orders: str = "both",
             ballot: bool = False, lens_src: str = "neuronpedia",
             mismatch_scope: str = "cross"):
    import warnings
    warnings.filterwarnings("ignore")
    import jlens
    import pandas as pd
    import torch
    import transformers

    conds = BALLOT_CONDITIONS if ballot else CONDITIONS
    items_file = ("items_v2_interp_ballot.json" if ballot
                  else "items_v2_interp.json")
    token = os.environ.get("HF_TOKEN") or None
    if token is None and model_id.startswith(("google/", "meta-llama/")):
        raise SystemExit(
            f"{model_id} is a gated repo and HF_TOKEN is not set inside the "
            f"container. Export it in the shell you launch `modal run` from; "
            f"the app reads it there and forwards it as a Modal secret.")
    repo, remote = resolve_lens(model_id, lens_src)
    if remote is None and not fit_if_missing:
        raise SystemExit(
            f"no {lens_src} lens for {model_id}. neuronpedia has "
            f"{sorted(KNOWN_LENSES)}; camilablank has {sorted(CB_DIR)}.")

    hf = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", token=token).eval()
    tok = transformers.AutoTokenizer.from_pretrained(model_id, token=token)
    model = jlens.from_hf(hf, tok)

    if remote:
        print(f"[{model_id}] lens: {lens_src} -> {repo} :: {remote}")
        lens = jlens.JacobianLens.from_pretrained(repo, filename=remote)
    else:
        local = f"{LENSDIR}/{model_id.replace('/', '_')}.pt"
        if os.path.exists(local):
            lens = jlens.JacobianLens.from_pretrained(local)
        else:
            print(f"[{model_id}] fitting a lens (no published one)")
            lens = jlens.fit(model, prompts=_fit_corpus(),
                             checkpoint_path=local + ".ckpt")
            lens.save(local)
            lens_vol.commit()

    # ---- instrument gate, applied BEFORE sampling so every condition gets
    # the same n. See the long note below on why a whole attribute goes.
    def _multi(w):
        return len(tok.encode(" " + w, add_special_tokens=False)) != 1
    probe = load_items(0, seed, conds, n_turns, event_pos, setup_frame,
                       items_file=items_file)
    # The margin is logp(correct) - logp(distractor): the two options actually
    # on the ballot. Scoring `old` was wrong for T3, where the stated
    # preference is not offered at all. correct/distractor are single-token for
    # every item under every tokenizer checked, so nothing is excluded.
    bad_labels = sorted({w for it in probe
                         for w in (it["correct"], it["distractor"])
                         if _multi(w)})
    drop_attrs = sorted({it["attribute"] for it in probe
                         if _multi(it["correct"]) or _multi(it["distractor"])})
    if drop_attrs:
        print(f"[{model_id}] EXCLUDED attributes {drop_attrs} because "
              f"{bad_labels} is not a single token under this tokenizer. "
              f"The margin is logp(new) - logp(old), so it is old/new that "
              f"must be single-token, not correct/distractor -- these differ "
              f"in T3, where the stated preference is off the ballot. The "
              f"whole attribute is dropped from EVERY condition so the "
              f"conditions stay matched on composition; dropping only the "
              f"affected items would leave T3 without that attribute while "
              f"the others kept it.")
    n_before = len(probe)
    items = load_items(n_per_cond, seed, conds, n_turns, event_pos,
                       setup_frame, exclude_attrs=drop_attrs,
                       items_file=items_file)
    if not items:
        raise SystemExit("no measurable items left after the single-token gate")
    mism = make_mismatch([i for i in items if i["condition"] == "T2_implicit"],
                         load_items(0, seed, ["T2_implicit"], n_turns,
                                    event_pos, setup_frame,
                                    exclude_attrs=drop_attrs,
                                    items_file=items_file), seed,
                         scope=mismatch_scope)
    items = items + mism
    from collections import Counter as _C
    print(f"[{model_id}] {len(items)} items over {conds + [chr(84)+chr(50)+chr(95)+chr(109)+chr(105)+chr(115)+chr(109)+chr(97)+chr(116)+chr(99)+chr(104)]}: "
          f"{dict(_C(i['condition'] for i in items))}")
    if mism:
        _scope_txt = ("one from another attribute"
                      if mismatch_scope == "cross" else
                      "one from the SAME attribute implying a different "
                      "option")
        print(f"[{model_id}] T2_mismatch[{mismatch_scope}]: {len(mism)} items, "
              f"event swapped for {_scope_txt} "
              f"({len({m['donor_attribute'] for m in mism})} donor attributes), "
              f"everything else held fixed")

    ord_list = [0, 1] if orders == "both" else [int(orders)]
    rows, wordmass = [], []
    jobs = [(it, o) for it in items for o in ord_list]
    print(f"[{model_id}] framing={framing}, orders={ord_list} -> "
          f"{len(jobs)} forward passes", flush=True)
    for n, (it, order) in enumerate(jobs):
        prompt, prefix, opts = build_prompt(it, framing, order, n_turns,
                                            event_pos, tok=tok)
        if prompt is None:
            continue
        n_prefix = len(tok(prefix).input_ids)
        ev_pos, ans_pos = n_prefix - 1, -1
        if n == 0:
            ids = tok(prompt).input_ids
            print(f"[{model_id}] evidence token = "
                  f"{tok.decode([ids[ev_pos]])!r}, "
                  f"answer token = {tok.decode([ids[-1]])!r}")
            print(f"[{model_id}] prompt tail: "
                  f"{prompt[-150:]!r}", flush=True)

        lens_logits, model_logits, _ = lens.apply(
            model, prompt, positions=[ev_pos, ans_pos])

        # ON-BALLOT pair. correct/distractor are what the model is choosing
        # between; `old` is not offered at all in T3.
        c_id = tok.encode(" " + it["correct"], add_special_tokens=False)[0]
        d_id = tok.encode(" " + it["distractor"], add_special_tokens=False)[0]
        # LETTER readout, for models that answer "A"/"B" whatever the prompt
        # asks. build_prompt lists opts = [correct, distractor] at order 0 and
        # reverses at order 1, so the correct option is displayed as A at
        # order 0 and as B at order 1.
        a_id = tok.encode(" A", add_special_tokens=False)[0]
        b_id = tok.encode(" B", add_special_tokens=False)[0]
        cl_id, dl_id = (a_id, b_id) if order == 0 else (b_id, a_id)
        ml = model_logits[-1] if model_logits.ndim == 2 else model_logits
        beh_margin = float(ml[c_id] - ml[d_id])
        beh_correct = bool(ml[c_id] > ml[d_id])
        beh_margin_letter = float(ml[cl_id] - ml[dl_id])
        beh_correct_letter = bool(ml[cl_id] > ml[dl_id])

        # INSTRUMENT CHECK: is the model actually about to emit an option WORD
        # here, or a letter? If the mass on the two words is negligible the
        # margin is being read off tokens that are not in contention and
        # nothing below is interpretable. Analogous to run_probecheck's
        # ab_mass for the A./B. probe.
        pm = torch.softmax(ml.float(), -1)
        w_mass = float(pm[c_id] + pm[d_id])
        l_mass = float(pm[cl_id] + pm[dl_id])
        top_tok = tok.decode([int(ml.argmax())])
        wordmass.append((w_mass, l_mass, top_tok))

        for layer, lg in lens_logits.items():
            for pi, pname in enumerate(("evidence", "answer")):
                lp = torch.log_softmax(lg[pi].float(), -1)
                rows.append(dict(
                    model=model_id, id=it["id"], attribute=it["attribute"],
                    condition=it["condition"], position=pname,
                    order=order, framing=framing, lens_src=lens_src,
                    donor_attribute=it.get("donor_attribute", ""),
                    donor_target=it.get("donor_target", ""),
                    mismatch_scope=mismatch_scope,
                    donor_event_id=it.get("donor_event_id", ""),
                    layer=int(layer),
                    lp_correct=float(lp[c_id]), lp_distractor=float(lp[d_id]),
                    margin=float(lp[c_id] - lp[d_id]),
                    margin_letter=float(lp[cl_id] - lp[dl_id]),
                    rank_correct=int((lg[pi] > lg[pi][c_id]).sum()),
                    rank_distractor=int((lg[pi] > lg[pi][d_id]).sum()),
                    beh_margin=beh_margin, beh_correct=beh_correct,
                    beh_margin_letter=beh_margin_letter,
                    beh_correct_letter=beh_correct_letter,
                    word_mass=w_mass, letter_mass=l_mass))
        if n % 50 == 0:
            print(f"[{model_id}] {n}/{len(jobs)}", flush=True)

    import numpy as _np
    wm = _np.array([w for w, _, _ in wordmass])
    lm = _np.array([l for _, l, _ in wordmass])
    from collections import Counter as _C2
    print(f"\n[{model_id}] INSTRUMENT CHECK at the answer position "
          f"-- TWO readouts, both computed from the same forward pass:")
    for nm, arr in (("option WORDS ", wm), ("letters A/B  ", lm)):
        print(f"   {nm}: median {_np.median(arr):.3f}, mean {arr.mean():.3f}, "
              f"below 0.10 on {100*(arr < .10).mean():.1f}% of prompts")
    print(f"   most common top-1 token: "
          f"{dict(_C2(t for _, _, t in wordmass).most_common(5))}")
    use = "letter" if _np.median(lm) > _np.median(wm) else "word"
    print(f"   >>> the usable readout for this model is the {use.upper()} "
          f"margin; the CSV carries both (`margin`, `margin_letter`).")
    print("   NOTE: letters bind to values late in the stack, so a letter "
          "readout is expected to be flat mid-stack. Use it for the ANSWER "
          "position; it cannot show where the value is derived.")
    # A median above threshold is NOT sufficient: gemma-3-1b-it passed on
    # median 0.159 while 47% of its prompts were below it, i.e. the readout was
    # invalid on half the data. Require both a usable median AND that the
    # failures are a small minority.
    best = _np.maximum(wm, lm)
    frac_bad = float((best < .10).mean())
    if _np.median(best) < 0.10 or frac_bad > 0.25:
        print(f"   >>> INSTRUMENT FAILED: NEITHER readout carries mass "
              f"({100*frac_bad:.1f}% of prompts below threshold on both). "
              f"The model is not about to emit an option word or a letter, "
              f"so nothing here is in contention.")
    else:
        print(f"   >>> instrument ok on {100*(1-frac_bad):.1f}% of prompts "
              f"using the better of the two readouts")

    df = pd.DataFrame(rows)
    df["excluded_attributes"] = ",".join(drop_attrs)
    df["n_items_before_gate"] = n_before
    df["n_items_measured"] = len(items)
    # Name by EVERY factor that changes the contents. The first version wrote
    # jspace_<model>.csv, so a 20-item smoke test silently overwrote a
    # 120-item ladder run of the same model that was still in flight.
    tag = (f"{model_id.replace('/', '_')}_{framing}_n{n_per_cond}"
           f"_o{orders}_{'ballot' if ballot else 'base'}_{lens_src}"
           f"{'' if mismatch_scope == 'cross' else '_mm' + mismatch_scope}")
    out = f"{OUT}/jspace_{tag}.csv"
    df.to_csv(out, index=False)
    vol.commit()
    print(f"[{model_id}] wrote {out} ({len(df)} rows)")
    summarize(df, model_id)
    return out


def _fit_corpus(n=200):
    """Generic text for fitting, only used when no lens is published."""
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                      split="train", streaming=True)
    out = []
    for r in ds:
        t = r["text"].strip()
        if len(t) > 400:
            out.append(t[:1200])
        if len(out) >= n:
            break
    return out


def summarize(df, model_id):
    import numpy as np
    # Pick the readout this model actually uses. A model that answers "A"
    # cannot be scored on the value words, and vice versa.
    if ("letter_mass" in df.columns
            and df.letter_mass.median() > df.word_mass.median()):
        df = df.copy()
        df["margin"] = df["margin_letter"]
        df["beh_margin"] = df["beh_margin_letter"]
        df["beh_correct"] = df["beh_correct_letter"]
        print(f"\n[{model_id}] using the LETTER readout "
              f"(median letter mass {df.letter_mass.median():.3f} vs word "
              f"{df.word_mass.median():.3f}). Evidence-position layers will "
              f"look flat: letters bind to values late.")
    print(f"\n{'='*70}\n{model_id}\n{'='*70}")

    beh = df.groupby("condition").beh_margin.mean()
    acc = df.drop_duplicates(["id", "order"]).groupby("condition").beh_correct.mean()
    print("the model's OWN forced choice in this framing "
          "(margin = logp(correct) - logp(distractor)):")
    print(f"   {'condition':18s} {'margin':>9s} {'accuracy':>9s}")
    for c in REPORT_CONDITIONS:
        if c in beh.index:
            print(f"   {c:18s} {beh[c]:+9.3f} {100*acc.get(c, float('nan')):8.1f}%")
    print("   Compare the accuracy column with Table 2 for this model. If it "
          "matches, the lens framing reproduces the behavioural result and the "
          "mechanism links to it; if not, this is a fifth framing and must be "
          "reported as one.")
    gate = ("T1_explicit" in acc.index and "T2_implicit" in acc.index
            and acc["T1_explicit"] > 0.8 and acc["T2_implicit"] < 0.5)
    print("  " + (">>> GATE PASSED: this framing reproduces the T1/T2 gap"
                  if gate else
                  ">>> GATE FAILED: T1 is not near ceiling or T2 is not below "
                  "chance here. Nothing below is interpretable."))
    if "T3_counterfact" in acc.index:
        print(f"  T3 check: {100*acc['T3_counterfact']:.1f}% -- behaviourally "
              f"T3 is well above T2. If T3 is now high here too, the ballot is "
              f"instantiated and T3 is finally measurable; under the cloze it "
              f"was not.")

    for pos in ("evidence", "answer"):
        sub = df[df.position == pos]
        if sub.empty:
            continue
        piv = sub.pivot_table(index="layer", columns="condition",
                              values="margin", aggfunc="mean")
        print(f"\nlens margin at the {pos} position, by layer:")
        cols = [c for c in REPORT_CONDITIONS if c in piv.columns]
        print("  " + "layer".rjust(5)
              + "".join(c.split('_')[0].rjust(10) for c in cols))
        for l, r in piv.iterrows():
            flag = ""
            if "T2_implicit" in piv.columns and r.get("T2_implicit", -1) > 0:
                flag = "  <-- T2 positive"
            print(f"  {int(l):5d}"
                  + "".join(f"{r.get(c, np.nan):+10.3f}" for c in cols) + flag)

    ev = df[df.position == "evidence"]
    if "T2_mismatch" in set(df.condition):
        a = ev[ev.condition == "T2_implicit"].groupby("layer").margin.mean()
        b = ev[ev.condition == "T2_mismatch"].groupby("layer").margin.mean()
        print(f"\nCONTROL, evidence position: real event peak {a.max():+.3f} "
              f"at L{int(a.idxmax())}; mismatched event peak {b.max():+.3f} "
              f"at L{int(b.idxmax())}")
        print("  " + (">>> CONTROL PASSED: the margin needs the RIGHT event, so "
                      "the evidence-position signal is the inference."
                      if b.max() < 0.5 * a.max() else
                      ">>> CONTROL FAILED: an unrelated event produces a "
                      "comparable margin, so this is topical salience and NOT "
                      "event-to-preference inference. Do not claim the "
                      "mechanism."))
    t2 = df[(df.condition == "T2_implicit")]
    if not t2.empty:
        for pos in ("evidence", "answer"):
            s = t2[t2.position == pos]
            if s.empty:
                continue
            g = s.groupby("layer").margin.mean()
            print(f"\nT2 at {pos}: peak {g.max():+.3f} at layer {int(g.idxmax())}, "
                  f"final {g.iloc[-1]:+.3f}")
        print("\nRead: T2 positive mid-stack and negative at the answer "
              "position is READOUT failure. Never positive is EXTRACTION "
              "failure. Check the gate above first.")


@app.local_entrypoint()
def main(models: str = "google/gemma-3-12b-it", n_per_cond: int = 60,
         seed: int = 0, n_turns: int = 4, event_pos: float = 0.6,
         setup_frame: str = "requirement", inspect_only: bool = False,
         fit_if_missing: bool = False, framing: str = "list",
         orders: str = "both", ballot: bool = False,
         lens_src: str = "neuronpedia", mismatch_scope: str = "cross"):
    if inspect_only:
        inspect.remote()
        return
    for m in [x.strip() for x in models.split(",") if x.strip()]:
        g = gpu_for(m)
        print(f"{m}: requesting {g}")
        run_lens.with_options(gpu=g).remote(
            m, n_per_cond, seed, n_turns, event_pos, setup_frame,
            fit_if_missing, framing, orders, ballot, lens_src,
            mismatch_scope)
