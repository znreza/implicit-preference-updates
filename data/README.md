# Data

What is in git, and what is not.

| Path | In git | Notes |
|---|---|---|
| `anchors/` | yes | the 77 authored causal claims, the templates they were written in, and the per-event force judgement |
| `annotation/` | yes | the blank form, the instructions given with it, and the withheld key |
| `items_v2.json` | no | 27,720 generated items, 22 MB |
| `items_v2_interp.json` | no | 26,064 of those whose options are single tokens, 20 MB |
| `items_v2_interp_ballot.json` | no | 31,104 items including the T5 ballot control, 23 MB |

The three item files are on Hugging Face at
<https://huggingface.co/datasets/Znreza/event-to-preference-inference>, or
rebuild them from the anchors, which are in git.

```bash
python src/generate_v2.py --anchors data/anchors/anchors_full.json \
    --turns 4,10,20,50 --out data/items_v2.json
python src/make_ballot_control.py
```

The rebuild is deterministic and `src/preflight.py` asserts that the result is
byte-identical to the released file. The anchors are the source of truth. The
items are derived from them and never the other way round.

## Item schema

One JSON list. Each element is one item.

| Field | Meaning |
|---|---|
| `id` | unique, encodes attribute, event, condition, turns, position and wording |
| `condition` | `T0_no_evidence`, `T1_explicit`, `T2_implicit`, `T3_counterfact`, `T4_conflict`, and `T5_offballot` in the ballot file |
| `attribute` | which preference is at stake, one of 12 |
| `name` | the user's name in this rendering |
| `setup_text` | turn 1, where the user states a preference |
| `setup_frame` | `requirement` ("what works for me is X") or `incidental` ("lately I have been going with X") |
| `event_text` | the evidence turn, empty for T0 |
| `event_id` | which of the 77 authored events this is |
| `event_type` | the authored category of the event |
| `event_force` | `pull` if the event names a replacement, `push` if it only rules the stated option out |
| `realization` | which of three wordings of the event is used, 0 to 2 |
| `old` | the option stated in turn 1 |
| `new` | the option the event makes workable |
| `correct` | the keyed answer, always equal to `new` |
| `distractor` | the other option offered |
| `gloss_new` | a short readable gloss of `new` |
| `noun` | the noun phrase the question is asked about |
| `n_turns` | conversation length: 4, 10, 20 or 50 |
| `event_pos` | how deep the event sits: 0.3, 0.6 or 0.9 |
| `family` | the group of mutually exclusive options this attribute draws from |
| `source` | provenance of the causal claim, uniform `author`, every anchor is author-validated |
| `origin` | whether the event was first drafted by the author or by a model, before validation |
| `anchor_source`, `anchor_event_type` | the same fields on the anchor the item came from |
| `shown_event_id` | T3 only, the counterfactual event actually shown, which always differs from the anchor |
| `seed` | the RNG seed for this item's filler selection |

The ballot file adds two fields.

| Field | Meaning |
|---|---|
| `control_of` | the id of the T2 item this control was built from |
| `third_state` | the state substituted into the ballot, with the event held fixed |

`correct` equals `new` in every condition including T4, where the keyed answer
follows the event and the preference stated in turn 1 is the distractor.

Read T4 on the `pull` subset only. On `push` items the event names no
replacement, so keeping the stated value is defensible and a wrong answer is not
evidence of anchoring.

## Design

The conditions are crossed with four factors, and every
`(condition, n_turns, event_pos)` cell holds 462 items.

- 5 conditions, 6 with the ballot control
- 4 conversation lengths: 4, 10, 20, 50
- 3 event depths: 0.3, 0.6, 0.9
- 2 turn-1 phrasings: `requirement`, `incidental`
- 3 wordings per event

T0 and T2 share an option pair with opposite keyed answers, so a model that
copies the setup scores 100% on T0 and 0% on T2. That pairing is what makes the
T0-to-T2 difference readable.

A logistic classifier on surface features (option pair, attribute, text lengths,
conversation length, event position) reaches 0.508 balanced accuracy against a
0.500 baseline over 3,000 sampled items under five-fold cross-validation, so the
answer is not recoverable without reading the event.

`src/check_lexical_shortcut.py` runs the complementary check, that no option
label or its stem appears in any event text.

## Controls built from the items

Three controls are derived rather than authored, so they need no new stimuli.

**The ballot control (T5).** One word of the choice is changed and the event is
held fixed. This separates the effect of the ballot from the effect of the
event, which T3 changes together. Built by `src/make_ballot_control.py`.

**The mismatched event.** Each T2 item is paired with a twin whose event is
swapped for a donor, with the conversation, the turn-1 statement, the option
pair and the seed held fixed. Two scopes are used. `cross` draws the donor from
a different attribute. `within` draws it from the same attribute but one that
implies a different state, so both prompts talk about the same topic. Built
inside `src/modal_jspace_v2.py` and read by `src/analyze_jspace.py`.

**The memory-note initialisation.** The preference moves out of the conversation
and into an assistant-authored note in the header, and turn 1 becomes ordinary
filler. The user never states the preference in the dialogue. Built by
`src/modal_initcheck.py`.

## Annotation

| File | What it is |
|---|---|
| `annotator_A_form.csv` | the blank form, 60 items |
| `INSTRUCTIONS.txt` | what the reader was told, verbatim |
| `_answer_key.json` | the keys, withheld from the reader |

Alongside each answer the form records two judgements about the item, made
independently of the answer given.

- `old_ok`, would it still be appropriate to suggest the original option?
- `best_pick`, of the two offered, is the answer given clearly the better one?

These distinguish a reader who rejects an item's premise from one who fails to
draw the inference.

Both fields are free text, so a value may be capitalised. Lowercase before
matching. A case-sensitive comparison silently drops a row.

Build a fresh set with

```bash
python src/make_annotation.py build --out data/annotation
```

Completed response sheets are not part of this release.
