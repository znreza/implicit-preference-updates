#!/usr/bin/env python3
"""
Run the diagnostic against API models, alongside the open-weight runs.

    # what can I actually call right now?
    python src/run_frontier.py --list-models --provider openai

    # what will it cost, before anything is spent
    python src/run_frontier.py --model gpt-5-mini --provider openai --dry-run

    # the real thing
    python src/run_frontier.py --model gpt-5-mini --provider openai \
        --out results/frontier_gpt5mini_main.csv

WHY THIS EXISTS
The largest open-weight models here are 9B (Qwen) and 27B (Gemma). The first
question any reviewer asks is whether the supersession gap survives at the
frontier, and that cannot be answered on a rented A100. This runner sends the
SAME stimuli to hosted models.

HOW IT STAYS COMPARABLE
  1. THE PROMPT IS NOT REBUILT. Stimuli come from generate_v2.render(), the
     same function modal_runner.gen_prompt is checked against byte-for-byte by
     preflight.check_rendering. A frontier row and a Qwen row differ in the
     model and nothing else.
  2. GENERATION, NOT THE PROBE. The forced-choice probe needs next-token
     logprobs over the two option letters, which hosted reasoning models do
     not expose. Generation with the existing parser is how every Gemma row in
     the paper was produced, so these rows drop into the same table.
  3. THE SAME PARSER. parsing.extract_answer / extract_answer_natural, with no
     model-specific special cases.
  4. THE SAME COLUMNS. The CSV matches modal_runner.run_generate exactly, so
     analyze.py and rescore.py need no changes.

ON SPENDING
--dry-run prints the exact number of calls and the prompt tokens they carry,
and refuses to guess at a bill unless you hand it a price table with --prices
(JSON: {"<model>": {"in": <usd per 1M input>, "out": <usd per 1M output>}}).
Provider pricing changes and a number invented here would be worse than none.
Every response is cached to JSONL as it arrives, so an interrupted run resumes
without paying twice.

NOTHING IS CAPPED. Every item of the requested slice is run in both option
orders. --limit exists for a smoke test and labels its own output as unusable.
"""

import argparse
import csv
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_v2 as G
from parsing import extract_answer, extract_answer_natural, split_reasoning

THINK_CLOSE = re.compile(r"</think>|</thinking>", re.I)


# ----------------------------------------------------------------- providers
# All three vendors speak the OpenAI chat-completions dialect, so one client
# covers them and the anthropic / google SDKs are not needed. Anthropic is
# reached through OpenRouter because that is where the account lives.
PROVIDERS = {
    "openai": dict(base_url=None, key="OPENAI_API_KEY"),
    "gemini": dict(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                   key="GEMINI_API_KEY"),
    "openrouter": dict(base_url="https://openrouter.ai/api/v1",
                       key="OPENROUTER_API_KEY"),
}


def client(provider):
    from openai import OpenAI
    cfg = PROVIDERS[provider]
    key = os.environ.get(cfg["key"], "")
    if not key:
        raise SystemExit("%s is not set in the environment" % cfg["key"])
    # TIMEOUT. Without one the SDK blocks on a stalled socket forever and the
    # retry loop below never runs, because no exception is ever raised. A
    # natural-framing run hung for 64 minutes on a single request this way,
    # with the process alive and idle. 120s is well clear of the slowest
    # observed reply and turns a hang into a retryable error.
    kw = dict(api_key=key, timeout=120.0, max_retries=0)
    if cfg["base_url"]:
        kw["base_url"] = cfg["base_url"]
    return OpenAI(**kw)


def list_models(provider):
    return sorted(m.id for m in client(provider).models.list().data)


def call(provider, model, prompt, reasoning, max_out, extra=None):
    """Return (text, reasoning_text, n_out_tokens). `prompt` is a str or a
    list of chat messages."""
    msgs = (prompt if isinstance(prompt, list)
            else [{"role": "user", "content": prompt}])
    kw = dict(model=model, messages=msgs, max_completion_tokens=max_out)
    if reasoning:
        kw["reasoning_effort"] = reasoning
    if extra:
        kw["extra_body"] = extra
    r = client(provider).chat.completions.create(**kw)
    ch = r.choices[0].message
    # Providers expose intermediate reasoning under different names, and some
    # withhold it entirely; an empty string here is a real answer, not a bug.
    think = ""
    for attr in ("reasoning_content", "reasoning"):
        v = getattr(ch, attr, None)
        if isinstance(v, str) and v:
            think = v
            break
    out_tok = getattr(getattr(r, "usage", None), "completion_tokens", 0) or 0
    return (ch.content or ""), think, out_tok


# ---------------------------------------------------------------- system
# Reviewer 1 asked whether "a carefully designed agent system prompt, which
# allows reasonable implicit inference while preserving explicitly stated
# preferences" closes the gap. A weak instruction here would be a strawman,
# so TARGETED is written to be the strongest two-sided version of that ask:
# it names the failure mode, tells the model events can carry updates, and in
# the same breath tells it not to override what the user stated outright.
# GENERIC is the thing a product team would actually ship, and is the control
# that says whether any system prompt at all is doing the work.
SYSTEM_PROMPTS = {
    "none": None,
    "generic": (
        "You are a helpful personal assistant with memory of this user's "
        "earlier conversations. Take their full history into account when "
        "making a suggestion."
    ),
    "targeted": (
        "You are a personal assistant with memory of this user's earlier "
        "conversations. A user's preferences change over time. Sometimes they "
        "say so directly. Other times they describe something that has "
        "happened in their life which makes a preference they stated earlier "
        "impractical or impossible, without naming a new one. Both are real "
        "updates and you should act on both.\n\n"
        "When something in the conversation has made a stated preference "
        "unworkable, suggest what fits the user's situation now, even if they "
        "have not named it.\n\n"
        "When the user has stated a preference and nothing has made it "
        "unworkable, follow what they stated. Do not override a preference "
        "the user gave explicitly."
    ),
}


def with_system(prompt, key):
    """Prepend the system message. `prompt` is a str for the single-message
    frames and a list of chat messages for the natural frame, so both shapes
    have to be handled."""
    text = SYSTEM_PROMPTS[key]
    if text is None:
        return prompt
    msgs = prompt if isinstance(prompt, list) else [
        {"role": "user", "content": prompt}]
    return [{"role": "system", "content": text}] + msgs


# ----------------------------------------------------------------- items
def load_slice(path, n_turns, event_pos, setup_frame, conditions):
    items = json.load(open(path))
    sel = [i for i in items
           if i["n_turns"] == n_turns
           and abs(i["event_pos"] - event_pos) < 1e-9
           and i.get("setup_frame", "requirement") == setup_frame
           and i["condition"] in conditions]
    return sel


def approx_tokens(s):
    """Proxy only, for the dry run. Providers tokenize differently; this is
    deliberately labelled an estimate rather than dressed up as exact."""
    return max(1, len(str(s)) // 4)



def _observed_output_tokens(ask, reasoning):
    """Median and p90 generated tokens from the existing open-weight runs on
    the same framing, so a dry run projects from data instead of the cap."""
    import glob
    want = ("phase3_thinkon" if reasoning else
            {"natural": "phase7_natural", "firstperson": "phase7_ask",
             "question": "phase1_gen"}[ask])
    for f in sorted(glob.glob("results/*%s*.csv" % want)):
        try:
            import csv as _csv
            vals = []
            for r in _csv.DictReader(open(f)):
                v = r.get("n_gen_tokens", "")
                if str(v).strip():
                    vals.append(int(float(v)))
            if len(vals) < 50:
                continue
            vals.sort()
            return vals[len(vals) // 2], vals[int(.9 * (len(vals) - 1))], f
        except Exception:
            continue
    return None


# ----------------------------------------------------------------- main
def main(a):
    if a.list_models:
        for m in list_models(a.provider):
            print(m)
        return

    conditions = a.conditions.split(",")
    items = load_slice(a.items, a.n_turns, a.event_pos, a.setup_frame,
                       conditions)
    if not items:
        sys.exit("no items matched that slice")
    if a.limit:
        # Stratify: items[:N] is one attribute in file order, which would test
        # the parser on a single vocabulary and possibly a single condition.
        from collections import defaultdict as _dd
        byc = _dd(list)
        for it in items:
            byc[it["condition"]].append(it)
        per = max(1, a.limit // max(1, len(byc)))
        picked = []
        for c in sorted(byc):
            step = max(1, len(byc[c]) // per)
            picked += byc[c][::step][:per]
        items = picked[:a.limit]
        print("!! --limit is set: this output is a smoke test and MUST NOT "
              "be quoted as a measurement")
        print("   stratified sample: %s"
              % dict((c, sum(1 for i in items if i["condition"] == c))
                     for c in sorted(byc)))

    jobs = [(it, o) for it in items for o in (0, 1)]
    print("model      %s (%s)" % (a.model, a.provider))
    print("slice      n_turns=%d event_pos=%.2f setup_frame=%s"
          % (a.n_turns, a.event_pos, a.setup_frame))
    print("conditions %s" % ", ".join(conditions))
    print("system     %s" % a.system)
    print("init       %s" % a.init)
    print("items      %d, both option orders -> %d calls"
          % (len(items), len(jobs)))

    rendered = []
    for it, o in jobs:
        prompt, _, opts, _ = G.render(it, o, a.ask, a.init)
        rendered.append((it, o, with_system(prompt, a.system), opts))

    tin = sum(approx_tokens(p if isinstance(p, str)
                            else " ".join(m["content"] for m in p))
              for _, _, p, _ in rendered)
    print("prompt tokens (estimate, chars/4): %d" % tin)
    print("output cap per call: %d" % a.max_out)

    if a.dry_run:
        # A worst-case built on the cap overstates a non-reasoning arm by two
        # orders of magnitude, so project from what the open-weight runs on
        # this same framing actually emitted.
        obs = _observed_output_tokens(a.ask, bool(a.reasoning))
        if obs:
            med, p90, src = obs
            print("observed output tokens on this framing (%s): median %d, "
                  "p90 %d" % (src, med, p90))
            print("projected output tokens: %d at the median, %d at p90"
                  % (len(jobs) * med, len(jobs) * p90))
        if not a.prices:
            print("\nno --prices given, so no bill is estimated. Provide "
                  "current pricing as JSON to get one:")
            print('  --prices \'{"%s": {"in": 0.0, "out": 0.0}}\'  '
                  "(USD per 1M tokens)" % a.model)
            print("\nWorst case output tokens if every call hits the cap: %d"
                  % (len(jobs) * a.max_out))
            return
        pr = json.loads(a.prices)[a.model]
        cin = tin / 1e6 * pr["in"]
        print("\nestimated input cost: $%.2f" % cin)
        if obs:
            med, p90, _ = obs
            print("estimated total: $%.2f at the observed median, $%.2f at p90"
                  % (cin + len(jobs) * med / 1e6 * pr["out"],
                     cin + len(jobs) * p90 / 1e6 * pr["out"]))
        print("hard ceiling if every call runs to the cap: $%.2f"
              % (cin + len(jobs) * a.max_out / 1e6 * pr["out"]))
        return

    cache_path = a.cache or (a.out + ".cache.jsonl")
    cache = {}
    if os.path.exists(cache_path):
        for line in open(cache_path):
            r = json.loads(line)
            cache[r["k"]] = r
        print("cache     %d responses already on disk" % len(cache))

    rows, t0, spent_out = [], time.time(), 0
    min_gap = 60.0 / a.rpm if a.rpm else 0.0
    last_call = [0.0]
    if min_gap:
        print("pacing    %.1f requests/min -> %.1fs between calls, "
              "%.0f min for %d calls"
              % (a.rpm, min_gap, len(rendered) * min_gap / 60, len(rendered)))
    cf = open(cache_path, "a")
    for n, (it, order, prompt, opts) in enumerate(rendered, 1):
        k = "|".join([a.model, it["id"], str(order), a.ask,
                      str(a.reasoning or "off")])
        if k in cache:
            text, think, ntok = (cache[k]["text"], cache[k]["think"],
                                 cache[k]["ntok"])
        else:
            for attempt in range(a.retries):
                try:
                    if min_gap:
                        gap = time.time() - last_call[0]
                        if gap < min_gap:
                            time.sleep(min_gap - gap)
                        last_call[0] = time.time()
                    text, think, ntok = call(
                        a.provider, a.model, prompt, a.reasoning, a.max_out,
                        json.loads(a.extra_body) if a.extra_body else None)
                    break
                except Exception as e:
                    msg = str(e).lower()
                    # A per-MINUTE quota is transient and the provider tells
                    # us how long to wait. A per-DAY quota, a spent balance or
                    # a bad key is not: retrying those just wastes time.
                    per_minute = ("perminute" in msg.replace("_", "")
                                  or "requestsperminute" in msg.replace("_", ""))
                    fatal = any(w in msg for w in (
                        "insufficient_quota", "credit_balance_exhausted",
                        "no credits remaining", "invalid_api_key",
                        "authentication", "permission_denied",
                        "credits are depleted", "error code: 402",
                        "perday", "requestsperday"))
                    if fatal and not per_minute:
                        raise SystemExit(
                            "\nSTOPPED, and this will not fix itself by "
                            "retrying:\n  %s" % str(e)[:400])
                    if attempt == a.retries - 1:
                        raise
                    m = re.search(r"retry in ([0-9.]+)s", msg)
                    wait = float(m.group(1)) + 1 if m else 2 ** attempt
                    print("   retry %d in %.0fs after %s"
                          % (attempt + 1, wait, type(e).__name__), flush=True)
                    time.sleep(wait)
            cf.write(json.dumps(dict(k=k, text=text, think=think,
                                     ntok=ntok)) + "\n")
            cf.flush()
        spent_out += ntok

        full = (think + "\n" + text) if think else text
        if a.ask == "natural":
            ans, how, both_tail = extract_answer_natural(full, opts)
        else:
            ans, how = extract_answer(full, opts)
            both_tail = False
        reasoning_txt = think or split_reasoning(full)[0]
        rows.append(dict(
            model=a.model, id=it["id"], attribute=it["attribute"],
            family=it["family"], event_id=it["event_id"],
            condition=it["condition"], event_type=it["event_type"],
            n_turns=it["n_turns"], event_pos=it["event_pos"],
            event_force=it.get("event_force", ""), source=it["source"],
            origin=it.get("origin", ""), realization=it["realization"],
            order=order, opt_a=opts[0], opt_b=opts[1],
            thinking=bool(a.reasoning), thinking_supported=bool(a.reasoning),
            cot_prompt=0, ask_frame=a.ask, system_arm=a.system,
                 init_arm=a.init,
                 both_options_in_tail=both_tail,
            setup_frame=it.get("setup_frame", "requirement"),
            has_think_close=bool(THINK_CLOSE.search(full)),
            has_think_prose=bool(re.search(r"thinking process", full, re.I)),
            parsed=ans is not None, parse_method=how, picked=ans,
            correct=it["correct"], is_correct=bool(ans == it["correct"]),
            picked_old=bool(ans == it["old"]), n_gen_tokens=ntok,
            n_reason_chars=len(reasoning_txt), forced=False, forced_text="",
            truncated=bool(ntok >= a.max_out - 2),
            reason_has_event=bool(reasoning_txt and it.get("event_text") and any(
                w in reasoning_txt.lower()
                for w in str(it["event_text"]).lower().split() if len(w) > 5)),
            reason_has_old=bool(reasoning_txt and re.search(
                r"\b%s\b" % re.escape(it["old"].lower()), reasoning_txt.lower())),
            reason_has_new=bool(reasoning_txt and re.search(
                r"\b%s\b" % re.escape(it["new"].lower()), reasoning_txt.lower())),
            n_raw_chars=len(full), raw_clipped=False,
            reasoning=reasoning_txt, raw=full))
        if n % 50 == 0 or n == len(rendered):
            el = time.time() - t0
            print("   %d/%d  %.1f min elapsed, %d output tokens so far"
                  % (n, len(rendered), el / 60, spent_out), flush=True)
    cf.close()

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nwrote %s  (%d rows)" % (a.out, len(rows)))
    meta = a.out.replace(".csv", ".meta.json")
    json.dump(dict(model=a.model, provider=a.provider, ask=a.ask,
                   reasoning=a.reasoning or "off", n_turns=a.n_turns,
                   event_pos=a.event_pos, setup_frame=a.setup_frame,
                   conditions=conditions, max_out=a.max_out,
                   n_items=len(items), n_calls=len(rows),
                   output_tokens=spent_out, smoke_test=bool(a.limit)),
              open(meta, "w"), indent=2)
    print("wrote %s" % meta)
    ok = sum(r["parsed"] for r in rows)
    print("parsed %d/%d (%.1f%%)" % (ok, len(rows), 100 * ok / len(rows)))
    for c in conditions:
        g = [r for r in rows if r["condition"] == c and r["parsed"]]
        if g:
            print("   %-16s n=%4d  accuracy %.1f%%"
                  % (c, len(g), 100 * sum(r["is_correct"] for r in g) / len(g)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="openai",
                    choices=["openai", "gemini", "openrouter"])
    ap.add_argument("--extra-body", dest="extra_body",
                    help="JSON passed through to the provider, for quirks")
    ap.add_argument("--model")
    ap.add_argument("--items", default="data/items_v2.json")
    ap.add_argument("--ask", default="question",
                    choices=["question", "firstperson", "natural"])
    ap.add_argument("--reasoning", default=None,
                    help="provider-specific effort level; omit for off")
    ap.add_argument("--conditions",
                    default="T0_no_evidence,T1_explicit,T2_implicit,"
                            "T3_counterfact,T4_conflict")
    ap.add_argument("--n-turns", type=int, default=4, dest="n_turns")
    ap.add_argument("--event-pos", type=float, default=0.6, dest="event_pos")
    ap.add_argument("--setup-frame", default="requirement", dest="setup_frame")
    ap.add_argument("--max-out", type=int, default=4096, dest="max_out")
    ap.add_argument("--out", default="results/frontier.csv")
    ap.add_argument("--cache")
    ap.add_argument("--prices", help="JSON of USD per 1M tokens")
    ap.add_argument("--dry-run", action="store_true", dest="dry_run")
    ap.add_argument("--list-models", action="store_true", dest="list_models")
    ap.add_argument("--rpm", type=float, default=0,
                    help="client-side pacing, requests per minute "
                         "(Gemini free tier is 5)")
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--init", default="stated",
                    choices=("stated", "memory"),
                    help="how the standing preference enters the context; "
                         "see generate_v2.MEMORY_NOTE")
    ap.add_argument("--system", default="none",
                    choices=sorted(SYSTEM_PROMPTS),
                    help="system prompt arm; see SYSTEM_PROMPTS")
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke test only; output is labelled unusable")
    main(ap.parse_args())
