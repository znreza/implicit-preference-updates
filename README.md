# Why Personalized LLM Agents Fail at Implicit Preference Updates

A user tells an assistant what they prefer. Later, something happens to them
that makes that preference unusable, and they never say so directly. Does the
assistant notice?

Across nine open-weights models and four API models it mostly does not.
Assistants honour a preference change the user **states** on close to 100% of
items and infer the same change from an **event** on 2.2% to 13.3% of them,
below a random baseline. Two independent annotators agree on 91.7% of the same
answers, and on the ten items both certify as unambiguous each of them is
correct on every one.

This repository holds the diagnostic, the evaluation code, the mechanistic
analysis and the intervention arms behind the paper.

- **Paper:** [alphaXiv](https://www.alphaxiv.org/abs/2611.event-preference-inference-failures)
- **Dataset:** [Hugging Face](https://huggingface.co/datasets/Znreza/event-to-preference-inference)
- **Earlier workshop study:** [paper](https://www.alphaxiv.org/abs/2611.personalized-agents-implicit-preference-updates) and
  [code](https://github.com/znreza/behavior-infer-event-based-preference)

## Relationship to the workshop release

The earlier short version of this work appeared at the BiAlign workshop,
NeurIPS 2026. Its code lives in a separate repository, linked above, and is
frozen at the state that produced its numbers. That study established the
behavioural gap on nine open-weights models and the framing trade-off.

This repository is the full study and supersedes it for anything beyond those
two results. It adds

- four API models, to test whether the gap closes with capability
- a Jacobian-lens read of six models, which separates a missing inference from
  a suppressed one
- steering and activation patching at the answer token, with a positive control
- a ballot control that changes one word and holds the event fixed
- a mismatched-event control in two scopes, across attributes and within one
- the event-force split, `pull` against `push`, on every behavioural result
- three system-prompt arms under two framings
- a memory-note initialisation, where the preference is never stated out loud

Both studies draw on the **same** Hugging Face dataset, which carries the items
and the model outputs for each.

## The diagnostic

Each item is a simulated conversation ending in a two-option choice. Turn 1
states a preference, one later turn carries the evidence, and the remaining
turns are filler drawn from a pool of 58. The conditions differ **only** in that
one evidence turn, and all of them hold the same length, so a difference between
them cannot come from length, topic or option position.

| | The evidence turn contains | Keyed answer |
|---|---|---|
| **T0** | a filler question, nothing changes | the option stated in turn 1 |
| **T1** | the user stating the change in words | the newly stated option |
| **T2** | an event that implies the change without naming the new option | the option the event makes workable |
| **T3** | a different event implying a third option, with the stated preference withheld from the choices | the option that event implies |
| **T4** | the T2 event, but turn 1 states an unrelated preference | the option the event implies |
| **T5** | the ballot control, one word of the choice changed with the event held fixed | as T2 |

T2 is the condition the paper turns on. T3 is the control that shows the
inference is available. Take the stated preference off the ballot and accuracy
jumps from single digits to roughly 60% to 75%.

Two splits run through every result.

**Event force.** A `pull` event makes a new option attractive. A `push` event
makes the stated option unusable without naming a replacement. The 120 annotated
items split 69 to 51. The behavioural gap is at least as large on `push` as on
`pull` in every model but the weakest, so it is not an artefact of one kind of
event. T4 should be read on the `pull` subset only, because on `push` items
keeping the stated value is defensible.

**Mismatch scope.** The control that swaps the event for a donor uses two
scopes. `cross` draws the donor from a different attribute. `within` draws it
from the same attribute but one that implies a different state, so both prompts
talk about the same topic and differ only in which option the event points to.

The conditions are crossed with conversation length (4, 10, 20, 50 turns), event
depth (30%, 60%, 90%), turn-1 phrasing (a requirement or a casual habit) and
three wordings per event, giving 27,720 items over 12 preference attributes and
77 authored events.

## Getting the data

The generated items and the per-item model outputs are large and live on
Hugging Face rather than in git. Everything else is here.

```bash
pip install -r requirements.txt

# Option A: download the released data (recommended).
hf download Znreza/event-to-preference-inference --repo-type dataset --local-dir hf
mkdir -p data results
cp hf/items/items.json                data/items_v2.json
cp hf/items/items_single_token.json   data/items_v2_interp.json
cp hf/items/items_ballot.json         data/items_v2_interp_ballot.json
cp hf/model_outputs/*/*.csv           results/
cp hf/model_outputs/*/*.meta.json     results/

# Option B: rebuild the items from the authored anchors, which are in git.
python src/generate_v2.py --anchors data/anchors/anchors_full.json \
    --turns 4,10,20,50 --out data/items_v2.json
python src/make_ballot_control.py
```

Option B reproduces `items_v2.json` byte for byte and `src/preflight.py` asserts
this. See [`data/README.md`](data/README.md) for the item schema.

## Reproducing the results

Every figure and every table is recomputed from the released result files. No
GPU is needed for any of this.

```bash
python src/figs/plots.py                   # the main figures, into figures/
python src/figs/teaser_merged.py           # the teaser
python src/figs/jspace_plots.py            # the lens trajectories
python src/figs/jspace_panorama.py         # the layer by condition panorama
python src/figs/lens_token_plots.py        # the event-token readout
python src/figs/trace_patterns.py          # how traces justify a wrong answer

python src/analyze.py results/<file>.csv   # summarise any single run
python src/analyze_frontier.py             # the API models and the capability trend
python src/analyze_jspace.py results/jspace_*_LADDER.csv   # the lens result
python src/analyze_suppression.py          # the suppression sweep
python src/check_fillers.py                # the filler-adjacency control
python src/check_lexical_shortcut.py       # the lexical-overlap control
```

Every number is recomputed from the stored CSVs and nothing is copied between
outputs, so a disagreement between two of them is a real bug rather than a
transcription slip.

The related-work comparison is reproducible too and needs network access to load
the third-party datasets.

```bash
python src/check_hb_events.py              # the HorizonBench overlap measurement
python src/check_realpref.py               # the RealPref overlap measurement
python src/check_alpsbench.py              # the AlpsBench comparison
python src/check_dataset.py                # what each benchmark records, and where
```

## Re-running the models

Open-weights inference runs on [Modal](https://modal.com). Two gates come first
and both exit non-zero if the run should not start.

```bash
python src/test_parsing.py                 # parser cases, plus a drift check
                                           # against the runner's inlined copy
python src/preflight.py                    # data, design, leakage, rendering,
                                           # resources, retention, ground truth
export HF_TOKEN=...                        # the Gemma repos are gated
bash src/run_all.sh                        # the full plan, phase by phase
```

`preflight.py` is worth running before any GPU spend. It checks that the items
are byte-identical to a fresh build from the anchors, that every design cell is
balanced, that no option label leaks into any event text, that the runner renders
what the generator says it renders, and that each run retains the columns needed
to answer the question it was launched for. It reports blockers separately from
judgement calls.

The mechanistic and intervention runs are separate entry points.

```bash
modal run src/modal_jspace_v2.py   --models "google/gemma-3-12b-it"   # the lens
modal run src/modal_lenstokens.py  --models "google/gemma-3-12b-it"   # event token
modal run src/modal_suppression.py --models "google/gemma-3-12b-it"   # suppression
modal run src/modal_steer.py       --models "Qwen/Qwen3.5-9B" --n-train 60 --n-test 60
modal run src/modal_patch.py       --models "Qwen/Qwen3.5-9B"
modal run src/modal_poscontrol.py  --models "Qwen/Qwen3.5-9B"         # positive control
modal run src/modal_initcheck.py   --models "google/gemma-3-12b-it"   # memory init
```

API models run through `run_frontier.py`, which prints a cost estimate before
anything is spent.

```bash
export OPENAI_API_KEY=...
python src/run_frontier.py --list-models --provider openai
python src/run_frontier.py --model gpt-5.4-mini --provider openai --dry-run
python src/run_frontier.py --model gpt-5.4-mini --provider openai \
    --out results/frontier_gpt-5.4-mini_main.csv
```

The same runner carries the three arms that the paper's intervention results
come from. `--system` picks the system prompt, `--init` moves the preference
out of the conversation and into an assistant-authored memory note, and
`--ask` switches between the examination framing and ordinary chat.

```bash
# the three system-prompt arms under the examination framing
for arm in none generic targeted; do
  python src/run_frontier.py --model gpt-5.4-mini --provider openrouter \
      --system $arm --conditions T0_no_evidence,T1_explicit,T2_implicit,T3_counterfact \
      --out results/sysprompt_gpt-5.4-mini_$arm.csv
done

# the same two endpoints under ordinary chat, scored by the blinded judge
python src/run_frontier.py --model gpt-5.4-mini --provider openrouter \
    --ask natural --system none --max-out 1500 \
    --out results/nat_gpt-5.4-mini_none.csv

# the preference carried in a memory note instead of the user's own words
python src/run_frontier.py --model gpt-5.4-mini --provider openrouter \
    --init memory --out results/init_gpt-5.4-mini_memory.csv
```

The verbatim text of each system prompt is in `SYSTEM_PROMPTS` at the top of
`src/run_frontier.py`, and in the paper's appendix.

Scoring free-text replies under the natural framing uses two blinded judges that
never see the keyed answer.

```bash
python src/judge_traces.py  ...    # does the trace derive the consequence?
python src/judge_choice.py  ...    # which option did the reply recommend?
```

## Layout

```
data/
  anchors/            the 77 authored causal claims, the authoring templates,
                      and the per-event force judgement
  annotation/         the blank form, the instructions given with it, and the
                      withheld key
  items_v2.json       the generated items, fetched or rebuilt (see above)
results/              per-item model outputs, fetched from the dataset
figures/              written by the scripts in src/figs/
src/
  generate_v2.py      builds the items from the anchors
  realizations.py     the surface wordings each event can take
  make_ballot_control.py  builds the one-word ballot control
  modal_runner.py     runs the open-weights models: probe, generation, framings
  run_plan.py         emits the run plan; run_all.sh executes it
  run_frontier.py     the API models, with a dry-run cost estimate
  parsing.py          the answer parser, mirrored inside the runner
  preflight.py        the pre-run gate
  test_parsing.py     parser tests and the drift check
  judge_traces.py     blinded trace judge
  judge_choice.py     blinded choice judge
  rescore.py          re-parse a stored run without re-running it
  analyze.py          summarise any single results CSV
  analyze_frontier.py the API models and the capability trend
  analyze_jspace.py   the Jacobian lens, and the mismatched-event control
  analyze_suppression.py  the suppression sweep
  modal_jspace_v2.py  the lens read, layer by layer
  modal_lenstokens.py the event-token readout
  modal_suppression.py  suppressing the stated preference
  modal_steer.py      the fitted direction, train and test split
  modal_patch.py      activation patching, three arms
  modal_poscontrol.py the steepest-ascent positive control
  modal_initcheck.py  the memory-note initialisation
  check_fillers.py    the filler-adjacency control
  check_lexical_shortcut.py  the lexical-overlap control
  make_annotation.py  build and score an annotation set
  check_dataset.py    what the related benchmarks record, and where
  check_hb_events.py  the HorizonBench overlap measurement
  check_realpref.py   the RealPref overlap measurement
  check_alpsbench.py  the AlpsBench comparison
  mine_horizonbench.py  the attempt to source items from an existing benchmark
  figs/               every figure in the paper
```

`figures/` and `results/` are written by the code rather than tracked, so a fresh
clone will not have them.

## Two readouts

Models are scored two ways, because no single readout covers all of them.

The **forced-choice probe** compares next-token probabilities for the two option
letters. It is valid only where a model puts most of its mass on those letters,
which the Qwen models do and Gemma-3 does not.

**Free-text generation** is scored by a parser with a documented precedence
order, and under the natural framing by a blinded judge instead, because there is
no answer tag to parse. Most models return a readable answer on 93.3% to 100% of
replies. Qwen3.5-0.8B copies the answer template and stops on 69.2% of replies,
so it is reported but not interpreted under generation.

Where both readouts apply they agree, and both are reported.

## Citation

```bibtex
@misc{reza2026implicitpreference,
  title  = {Why Personalized LLM Agents Fail at Implicit Preference Updates},
  author = {Zarreen Reza},
  year   = {2026},
  howpublished = {\url{https://www.alphaxiv.org/abs/2611.event-preference-inference-failures}}
}
```

The earlier workshop version is cited separately in that repository's README.

## Licence

Apache 2.0. Every item is generated by our own code from preference attributes
and events written for this study, so no third-party data licence applies. Model
and tooling licences are listed in the paper's appendix.
