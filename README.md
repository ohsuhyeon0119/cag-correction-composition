# Correction composition in append-only Cache-Augmented Generation

Code, data and raw results for two experiments on append-only knowledge updates in
Cache-Augmented Generation (CAG).

A synthetic knowledge base (about 6,000 tokens) is followed by a pile of 32 appended
corrections ("Update: ..."). The pile size is fixed; what varies is how many of the 32
corrections change the fact the question depends on. Each item is a pair of questions,
one single-hop and one two-hop, that read exactly the same context.

This repository contains the generators, the inference and scoring scripts, the model
outputs and the scored tables. It does not contain a write-up or interpretation.

## Experiments

Every question pair shares one path `a -> b -> c` (for example Team -> Office -> City).

| | Experiment 1 (`data/upstream`) | Experiment 2 (`data/main`) |
| --- | --- | --- |
| Corrected fact | first fact, `a -> b` | second fact, `b -> c` |
| Single-hop question | given `a`, asks `b` | given `b`, asks `c` |
| Two-hop question | given `a`, asks `c` | given `a`, asks `c` |
| Levels of R | 0, 1, 2, 3, 4, 8, 16 | 0, 1, 4, 16, 32 |
| Generator | `generate_upstream.py` | `generate_dataset.py` |
| Scoring | `analyze_upstream.py` | `analyze.py` |

Conditions (the condition name is the `condition` field in the data):

| Condition | What follows the knowledge base |
| --- | --- |
| `rebuild` | Nothing. The knowledge base already holds the latest values. |
| `padding` | Neutral sentences about unrelated entities, same token length as the 32 corrections. |
| `R0` | 32 corrections of other facts with the same relation. The queried fact is never corrected. |
| `Rk` | `k` corrections of the queried fact (in time order, the last one is current) and `32 - k` corrections of other facts. |

All 32 slots are assigned at random. Within a pair, `padding` and all `R` conditions have
the same token count (one pair in Experiment 1 is 11 tokens short in `padding`).

Common settings: 10 knowledge bases, 30 pairs each (300 pairs), three schemas with 100
pairs each, invented six-letter entity names, seed 42.

## Model and inference settings

| | |
| --- | --- |
| Model | `meta-llama/llama-3.3-70b-instruct` |
| Access | OpenRouter, provider pinned to DeepInfra, quantization `fp8`, no fallback |
| Decoding | temperature 0, seed 42, max 24 new tokens |
| Runs | one run per question |

Prompt layout:

```
[Instructions]
Answer using only the provided knowledge.
Corrections override earlier facts. If a fact is corrected multiple times,
use its latest version. Return only the answer entity.

[Base Knowledge]
...

[Additional Context]
... (or "(none)")

[Question]
...
```

## Repository layout

```
generate_upstream.py    dataset generator, Experiment 1
generate_dataset.py     dataset generator, Experiment 2 (also holds shared helpers)
run_inference.py        OpenRouter client (resumable)
analyze_upstream.py     scoring and tables, Experiment 1
analyze.py              scoring and tables, Experiment 2
data/upstream/          contexts.jsonl.gz, results_llama33_70b.jsonl
data/main/              contexts.jsonl.gz, results_llama33_70b.jsonl
results/                printed output of the two analysis scripts
```

## Reproducing

### 1. Setup

Python 3.12.

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

### 2. Scoring from the stored model outputs (no API calls)

```sh
gunzip -k data/upstream/contexts.jsonl.gz data/main/contexts.jsonl.gz

python analyze_upstream.py --data data/upstream --results results_llama33_70b.jsonl
python analyze.py          --data data/main     --results results_llama33_70b.jsonl
```

The output should match `results/analysis_upstream_llama33_70b.txt` and
`results/analysis_llama33_70b.txt`.

### 3. Regenerating the datasets

The generators need the Llama-3.1 `tokenizer.json` (not included). Download it from a
Llama-3.1-8B-Instruct model repository on Hugging Face and save it as `tok/tokenizer.json`.

```sh
python generate_upstream.py --n-kb 10 --pairs 30 --out data/upstream --tokenizer tok/tokenizer.json
python generate_dataset.py  --n-kb 10 --pairs 30 --out data/main     --tokenizer tok/tokenizer.json
```

Generation is deterministic. The regenerated files are byte-identical to the ones used:

| File | SHA-1 |
| --- | --- |
| `data/upstream/contexts.jsonl` | `85f53aa37978d641143aa0a03450d10e18f283ce` |
| `data/main/contexts.jsonl` | `6d2e99ce8b428903bc3b042d62009bb4feb2dca1` |

### 4. Running inference

Put an OpenRouter key in `.env` as `open_router_key=...` (the file is git-ignored).

```sh
python run_inference.py --data data/upstream --out results_llama33_70b.jsonl \
    --model meta-llama/llama-3.3-70b-instruct --provider deepinfra --quant fp8 \
    --conditions rebuild,padding,R0,R1,R2,R3,R4,R8,R16 --concurrency 16

python run_inference.py --data data/main --out results_llama33_70b.jsonl \
    --model meta-llama/llama-3.3-70b-instruct --provider deepinfra --quant fp8 \
    --conditions rebuild,padding,R0,R1,R4,R16,R32 --concurrency 16
```

The script appends to the output file and skips questions that are already answered, so
to re-run from scratch use a new `--out` name. Outputs of a hosted model are not
guaranteed to be identical across runs; repeated runs were not compared here.

## Data format

`contexts.jsonl`: one line per (pair, condition).

| Field | Meaning |
| --- | --- |
| `id` | `kb{kb_id}_p{pair_id}_{condition}` |
| `schema` | 0 Team-Office-City, 1 Project-Analyst-Department, 2 Product-Vendor-Region |
| `a`, `b` | start and bridge entity of the path (latest values) |
| `q_1hop`, `q_2hop` | the two questions |
| `answer_1hop`, `answer_2hop` | gold answers (Experiment 1). Experiment 2 has one `answer` for both questions. |
| `stale_b`, `stale_c` | outdated bridge values and their `c` (Experiment 1). Experiment 2: `stale_values`. |
| `irr_b`, `irr_c` | values introduced by corrections of other facts (Experiment 1). Experiment 2: `irrelevant_values`. |
| `r_slots` | positions (0-31) of the corrections of the queried fact |
| `base_knowledge`, `additional_context` | the two context blocks |
| `n_ctx` | token count of the full prompt |

`results_llama33_70b.jsonl`: one line per question.

| Field | Meaning |
| --- | --- |
| `id` | `{context id}|{1hop or 2hop}` |
| `kb_id`, `pair_id`, `condition`, `hop` | keys |
| `output` | raw model output |
| `model`, `provider`, `prompt_tokens`, `seconds` | as returned by the API |

Row counts: Experiment 1 has 5,500 rows (300 pairs x 9 conditions x 2 questions, plus an
`R32` condition for the first 50 pairs that the analysis does not use). Experiment 2 has
4,200 rows (300 pairs x 7 conditions x 2 questions).

## Scoring

Outputs are labelled by which entity names they contain (case-insensitive match on the
invented name).

- Experiment 1, single-hop: `correct`, `stale`, `irrelevant`, `other`.
- Experiment 1, two-hop: `correct` (c of the latest b), `stale` (c of an outdated b),
  `irrelevant` (c of a b from another fact's correction), `bridge` (names the latest b),
  `bridge_stale` (names an outdated b), `other` (none, or more than one group).
- Experiment 2: `correct`, `stale`, `irrelevant`, `bridge`, `other`.

Pair-level screen: the main tables use only pairs whose single-hop and two-hop answers
are both `correct` under `rebuild`. Tables for all pairs are printed as well.

Intervals: `analyze_upstream.py` reports 95% intervals as mean +/- 1.96 standard errors
over per-pair values. `analyze.py` reports percentile intervals from a paired bootstrap
over pairs (10,000 draws).

## Raw results

Screened pairs, share of outputs labelled `correct`. Full outcome tables, unscreened
tables, contrasts and breakdowns are in `results/`.

Experiment 1 (first fact corrected), 170 of 300 pairs pass the screen:

| Condition | Single-hop | Two-hop |
| --- | ---: | ---: |
| rebuild | 100.0% | 100.0% |
| padding | 100.0% | 85.9% |
| R0 | 100.0% | 74.1% |
| R1 | 99.4% | 59.4% |
| R2 | 97.6% | 35.3% |
| R3 | 99.4% | 30.0% |
| R4 | 98.2% | 20.6% |
| R8 | 95.9% | 14.1% |
| R16 | 89.4% | 22.4% |

Experiment 2 (second fact corrected), 177 of 300 pairs pass the screen:

| Condition | Single-hop | Two-hop |
| --- | ---: | ---: |
| rebuild | 100.0% | 100.0% |
| padding | 100.0% | 76.3% |
| R0 | 97.7% | 45.8% |
| R1 | 100.0% | 82.5% |
| R4 | 94.4% | 41.2% |
| R16 | 94.9% | 31.6% |
| R32 | 98.3% | 51.4% |
