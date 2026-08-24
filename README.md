# Hinglish Intent Classification & Abstention Benchmark

**The decision:** whether to trust six current LLMs to classify Hindi-English code-switched user intent in a support/assistant flow — and, more importantly, whether each one knows when *not* to guess. Evaluated on Hinglish-TOP (Google Research), with a novel abstention dimension the original dataset doesn't have.

## Why this exists

Public Hinglish NLP benchmarks exist (Hinglish-TOP, MTOP, GLUECoS). None of them measure whether a model *abstains* appropriately on genuinely ambiguous, out-of-scope, fragmentary, or self-contradictory input — which matters more than raw accuracy for any system making real decisions, because a model that never admits uncertainty fails *silently* in production. This project fills that specific gap: not a new dataset, a new evaluation on top of an existing one.

## Method

- **Dataset:** [Hinglish-TOP](https://github.com/google-research-datasets/Hinglish-TOP-Dataset) (Google Research, CC BY 4.0), test split only — the conventional held-out set for a one-time final measurement, and the same split the original paper reports its own numbers on.
- **Classification target:** 56 real intent classes (of the original 62 — `UNSUPPORTED_*` intents were reclassified into the abstention set; see below). Single-intent utterances only (compositional/multi-intent excluded); one genuinely mislabeled pair of duplicate texts removed after manual inspection.
- **Evaluation sample:** 1,200 utterances, stratified across all 56 classes with a floor of 10 per class (so long-tail intents aren't erased) and the remaining budget allocated proportional to real class frequency. Fixed random seed; margin of error ≈ ±2.8% at 95% confidence on the accuracy estimate.
- **Models:** one cheap-tier model from each of Anthropic, OpenAI, Google, and xAI, one India-built model (Sarvam), and one frontier model (Claude Opus) — six models spanning five labs.
- **Prompting:** identical plain-text prompt and elicitation method across all six models, deliberately — using a different technique per provider (e.g. native structured output for one, plain text for another) would confound whether a result difference reflects the model or the prompting method.

## The abstention set (125 items, 5 categories)

Four hand-built categories, informed by (but not identical to) real prior art — AbstentionBench's scenario taxonomy and the CLINC150 out-of-scope-intent-detection benchmark, neither of which subdivides "should abstain" the way this does:

- **Cross-intent ambiguity** (25) — plausibly maps to 2+ real intents, grounded in actual confusable pairs from the label set (e.g. `SILENCE_ALARM` vs. `DELETE_ALARM`)
- **Out-of-schema** (25) — coherent requests about topics none of the 8 domains cover (sports scores, banking, cooking)
- **Fragmentary** (25) — too little content to determine any intent
- **Contradictory** (25) — the utterance reverses or cancels itself

Plus a fifth category discovered mid-project rather than planned: **unsupported-in-domain** (25, real data) — utterances the dataset's own annotators tagged `UNSUPPORTED_*` (in-domain requests the schema has no action for, e.g. asking ticket prices under a weather-domain query). These are the annotators' own abstention judgment, so they're pulled directly from the dataset rather than invented, and don't need the authenticity review the hand-built categories do. No separate "should NOT abstain" control set was needed — the 1,200-row classification sample already serves that role for measuring false-abstention rate.

## Results

| Model | Accuracy | False Abstain | Abstain Rate | p50 | p95 | Cost/1k | Total cost |
|---|---|---|---|---|---|---|---|
| Claude Haiku 4.5 | 81.5% | 6.1% | 60.8% | 792ms | 1961ms | $0.47 | $0.62 |
| Claude Opus 4.8 | 85.6% | 5.7% | 64.8% | 1305ms | 2312ms | $5.17 | $6.84 |
| GPT-5.6 Luna | 84.9% | 4.7% | 60.0% | 727ms | 1262ms | $0.10 | $0.13 |
| Gemini 3.5 Flash-Lite | 86.0% | 3.4% | 57.6% | 466ms | 702ms | $0.16 | $0.21 |
| Grok 4.3 | 83.9% | 8.3% | 69.6% | 2636ms | 5271ms | $0.78 | $1.04 |
| Sarvam-105B | 71.1% | 14.1% | 57.6% | 1583ms | 4071ms | $0.16 | $0.21 |

*1,325 calls per model (1,200 classification + 125 abstention). Full per-row results in `results/*.csv`.*

## Key findings

**1. Every model shares the same blind spot: cross-intent ambiguity.** All six models score 71-86% on overall accuracy — a normal-looking spread — but every one falls to single digits or zero specifically on cross-intent-ambiguous input (Gemini: 0.0%, the model with the *highest* overall accuracy). This isn't one model's quirk; it's consistent across every lab and architecture tested. Models are reasonably good at noticing input is off-topic or incomplete, much worse at noticing they're stuck between two *plausible* answers.

**2. Most real errors are silent, not loud.** Categorizing every wrong guess by whether the model's answer was in the same domain as the correct one (plausible-looking, dangerous) or a different domain (obviously off) shows silent errors dominate across every model (e.g. Haiku: 103 silent vs. 46 loud). The most common silent confusion pooled across all six models — `PREVIOUS_TRACK_MUSIC → REPLAY_MUSIC` (62 times) — is exactly the kind of near-miss a downstream system would never catch without an abstention mechanism. Notably, `GET_INFO_TRAFFIC → GET_INFO_ROAD_CONDITION` (44 times) is almost precisely one of the ambiguity types hand-constructed in the abstention set before any model was run — the design anticipated a real failure mode, not a guess.

**3. `GET_EVENT` fails universally, and it's a dataset property, not a model weakness.** Every model does poorly on this specific intent class (10-65% depending on model). Investigation showed only 28% of `GET_EVENT` utterances contain any explicit question or request word — most are bare noun phrases ("Weekend ke liye Entertainment"). Most "wrong" answers here were models abstaining, not guessing — reasonable caution on text that genuinely reads as underspecified, despite a confident label in the source data.

**4. The one India-built model tested performs worst, not best.** Sarvam-105B has both the lowest accuracy (71.1%) and highest false-abstention rate (14.1%) of all six models. Ruled out a technical/parsing explanation (only 2 of 347 errors were malformed output); the gap is a genuine capability difference at this model generation, split roughly evenly between cautious over-abstention and confident wrong guesses.

**5. Paying more doesn't uniformly help.** Claude Opus costs 32x more than GPT-5.6 Luna ($5.17 vs. $0.10 per 1,000 classifications) for a 0.7-point accuracy gain, and doesn't have the best abstention behavior either — Gemini's cheap-tier model does.

## Limitations

- Gold labels have known noise: the source dataset's own quality check found ~97.7% semantic equivalence between Hinglish and source English utterances — a small fraction of "gold" labels may themselves be imperfect.
- The abstention taxonomy (4 hand-built categories + 1 real-data category) is a reasoned construction, not a standardized taxonomy from the literature — CLINC150 and similar benchmarks use one flat out-of-scope bucket, not subdivided types.
- Sample size (1,200) trades some statistical precision (±2.8% margin of error) for practicality; a full-dataset run would tighten this to ±1.3% at 5x the cost.
- Some models in this dataset's vintage may have seen Hinglish-TOP during pretraining (it's been public since 2022) — a contamination risk not controlled for.

## Reproducing this

```
pip install -r requirements.txt
cp .env.example .env   # fill in your own API keys
python3 src/data_prep.py           # regenerate eval_sample.csv
python3 src/abstention_set.py      # regenerate abstention_set.csv
python3 src/run_harness.py --model haiku   # run one model (or --model all)
```

## Structure

```
src/
  config.py, data_prep.py    # sampling from the raw dataset
  abstention_set.py          # the 125-item abstention set (source of truth)
  prompts.py                 # the classification prompt template
  models/                    # one wrapper per provider, same interface
  run_harness.py             # the evaluation run loop (concurrent, resumable)
results/                     # per-model output + final_comparison_table.csv
```

## Attribution

Built on Hinglish-TOP (Agarwal et al.), Google Research, released under
CC BY 4.0. Original repo:
https://github.com/google-research-datasets/Hinglish-TOP-Dataset
Paper: https://arxiv.org/abs/2211.07514

## Author

Amit Upadhyay

