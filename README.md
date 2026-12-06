# Agentic patent claim formulation

COMP/ELEC 554 (Computer Systems Architecture, Rice University, Fall 2026) course project by
Qinzhen Ma. An implementation of the pipeline in *Multi-Objective Patent Claim Formulation and
Optimization using Agentic Generative AI Architecture* (S. Sharma, IEEE GAISS 2026): a claim
is scored on six metrics, an orchestrator turns the scores into a priority vector, a prompt
compiler turns the priorities into editing directives, and a language model revises the
claim until the utility converges.

The final report is `report.pdf`.

## Status

Done and tested offline (32 tests, no network needed):

- Every component of the pipeline: Disclosure Knowledge Graph (DKG), Scoring Agent (six
  metrics), orchestrator, prompt compiler, Compliance Agent, refinement loop, model adapter
  with per-call token and latency logging, batch evaluation and summary tables.
- A data pipeline over the Harvard USPTO Patent Dataset (HUPD): 3,265 of the 26,808
  applications in its January 2016 sample are granted, fall in the paper's eight domains and
  have an independent method claim. The live evaluation set is the first three per domain.
- An extractive DKG constructor (`claimopt/extract.py`, no model) and an offline study of the
  metrics on all 3,265 as-filed claims, including five controlled edits that each target one
  metric, and a timing and prompt-size study of one refinement iteration.

Not done: **the live evaluation with a model.** No Anthropic credentials were available, so
no claim has yet been refined by a model. The commands are below.

## Offline results in brief

From `results/offline/summary.json` (3,265 as-filed method claims, extractive DKGs):

| | U | B | N | D | F | A | K |
|---|---|---|---|---|---|---|---|
| Mean | 0.714 | 0.74 | 0.51 | 0.74 | 0.96 | 0.35 | 0.32 |
| Standard deviation | 0.068 | 0.042 | 0.268 | 0.119 | 0.058 | 0.209 | 0.134 |

| Controlled edit | Target | Moved as expected | Mean change of target | Mean change of U |
|---|---|---|---|---|
| "comprising" to "consisting of" | B down | 99.4% | -0.006 | -0.001 |
| drop the last element | N down | 43.5% | -0.057 | -0.002 |
| first "a" after the transition to "the" | F down | 80.4% | -0.057 | -0.009 |
| append a result clause | A up | 100% | +0.060 | -0.010 |
| merge all elements into one | K up | 99.9% | +0.131 | -0.014 |

- Abstraction risk is highest for Consumer Electronics (0.45) and Computer Science (0.40)
  claims and lowest for Electrical Engineering (0.26).
- Merging elements also raises novelty (+0.029) and fidelity (+0.015): a coupling an
  optimizer could exploit.
- Scoring a claim takes 9.9 ms (median, 24 patents); building the priority vector and the
  prompt 0.19 ms. The model calls set the time and cost: an estimated $0.65 to $1.48 per
  patent at 20 iterations with Claude Opus 5.5.

## Layout

| Path | What it is |
|---|---|
| `claimopt/models.py` | DKG (entities, relations, novelty flags, observability) and the score vector. |
| `claimopt/textproc.py` | Claim text analysis: elements, operators, noun phrases, WordNet lookups. |
| `claimopt/scoring.py` | Scoring Agent: the six metrics and the findings behind them. |
| `claimopt/orchestrator.py` | Optimization Orchestrator: score history to priority vector and directives. |
| `claimopt/prompts.py` | Agent instructions, JSON schemas, and the Optimization Prompt Compiler. |
| `claimopt/agents.py` | Model-backed agents: DKG constructor and validation, first draft, Compliance Agent. |
| `claimopt/extract.py` | Extractive DKG constructor (noun phrases, keyword and WordNet types, IDF novelty, co-occurrence relations). |
| `claimopt/pipeline.py` | The refinement loop and its trace (`trace.json`, `scores.csv`). |
| `claimopt/llm.py` | Model access with a per-call log of role, tokens and latency. |
| `claimopt/data.py` | Readers for HUPD archives and USPTO grant full-text files; CPC-to-domain mapping. |
| `claimopt/evaluate.py` | Batch runs and the paper's tables, plus cost per iteration. |
| `examples/` | Two hand-built cases, each with a disclosure, a DKG, a weak claim and a revised claim. |
| `scripts/hupd_funnel.py` | Counts the applications surviving each selection rule (`results/funnel.json`). |
| `scripts/prepare_dataset.py` | Selects the evaluation patents (`data/patents.jsonl`). |
| `scripts/offline_study.py` | The offline study (`results/offline/`). |
| `scripts/time_pipeline.py` | Local time and prompt sizes per iteration (`results/timing.json`). |
| `scripts/run_batch.py`, `scripts/summarize_batch.py` | The live evaluation and its tables. |
| `scripts/score_examples.py` | Scores the hand-built examples. |
| `scripts/make_agentic_figures.py` | Draws the four figures of `report.pdf` from `results/` (into `report/figures/`). |
| `report.pdf` | The final report (IEEE conference format). |
| `tests/` | 32 offline tests. |
| `results/` | Outputs of the offline study, the selection counts and the timing. |

## Setup

```bash
python -m venv --system-site-packages .venv
```

```bash
.venv/Scripts/python -m pip install -r requirements.txt
```

```bash
.venv/Scripts/python scripts/setup_nltk.py
```

The last step downloads WordNet, its information-content table and a POS tagger into
`nltk_data/` (about 60 MB).

Run the tests:

```bash
.venv/Scripts/python -m pytest -q
```

## Data

The HUPD January 2016 sample (388 MB, CC BY-SA 4.0) comes from Hugging Face and is read
directly from the archive; it is not redistributed here.

```bash
.venv/Scripts/python -c "from huggingface_hub import hf_hub_download; hf_hub_download('HUPD/hupd', 'data/sample-jan-2016.tar.gz', repo_type='dataset', local_dir='data/hupd')"
```

```bash
.venv/Scripts/python scripts/hupd_funnel.py data/hupd/data/sample-jan-2016.tar.gz --out results/funnel.json --eligible data/hupd_eligible.jsonl
```

```bash
.venv/Scripts/python scripts/prepare_dataset.py data/hupd/data/sample-jan-2016.tar.gz --per-domain 3 --out data/patents.jsonl
```

`prepare_dataset.py` also reads USPTO weekly grant full-text files (`ipgYYMMDD.zip`).

## Offline study (no model)

```bash
.venv/Scripts/python scripts/offline_study.py data/hupd_eligible.jsonl --out results/offline --workers 16
```

```bash
.venv/Scripts/python scripts/time_pipeline.py data/patents.jsonl --out results/timing.json
```

The first takes about 100 seconds on 20 worker processes.

Score claims against a DKG:

```bash
.venv/Scripts/python -m claimopt score --dkg examples/chair/dkg.json examples/chair/claim_initial.txt examples/chair/claim_revised.txt -v
```

## Live evaluation (needs credentials, spends tokens)

Sign in with `ant auth login`, or set `ANTHROPIC_API_KEY` in your own shell. Then:

```bash
.venv/Scripts/python scripts/run_batch.py --data data/patents.jsonl --out runs/batch --max-iters 20
```

```bash
.venv/Scripts/python scripts/summarize_batch.py runs/batch --out results
```

The batch is resumable: finished patents are skipped. The estimated cost for the 24 patents
is $16 to $35 at Claude Opus 5.5 prices ($4 and $20 per million input and output tokens).
One patent can also be run from a disclosure file:

```bash
.venv/Scripts/python -m claimopt run --disclosure examples/chair/disclosure.txt --out runs/chair --max-iters 20
```

Requests to `claude-opus-5-5` are sent with the server-side refusal fallback enabled, so a
request declined by a safety classifier is retried on a fallback model instead of failing.

## How the metrics are computed

The paper names the metrics and their inputs but not the parsers, constants or weights. The
formulas below are this project's reading. Every score lies in [0, 1]; the utility is
`(B + N + D + F + (1 - A) + (1 - K)) / 6`.

| Metric | Computation here |
|---|---|
| Breadth B | Mean of three parts. Lexical: `1 - IC(head noun) / IC_max` averaged over noun phrases, with WordNet information content from the Brown corpus. Structural: core phrases over core phrases plus modifiers, where adjectives, adverbs and limiting operators count as modifiers. Effective: share of head nouns that are not boundary-less terms such as "thing". |
| Novelty N | Share of the novelty-bearing subgraph the claim keeps: novel entities mentioned, plus novel relations whose two ends appear in the same claim element. |
| Detectability D | Mean observability coefficient of the entities the claim mentions, from 1.0 (external structure) to 0.1 (internal firmware); the intermediate values in `models.py` are assumptions. |
| Fidelity F | Mean of ordering, antecedent basis, dependency and terminology consistency, each found by rules over noun phrases and entity mentions. |
| Abstraction risk A | `tanh(0.5 * functional verbs / structural nouns)`. The paper specifies a sigmoid and a scale without values. |
| Complexity K | Mean of three saturating terms: clause markers in the densest element, mean element length, and clause markers per 100 words. |

## Differences from the paper

| Paper | Here |
|---|---|
| GPT-4.1 at temperature 0 | Claude Opus 5.5 (`claude-opus-5-5`) at medium effort; it accepts no temperature setting, so runs need not repeat exactly. |
| LangGraph | A plain Python loop in `pipeline.py`. |
| DKG from dependency parsing, NER and OpenIE | One structured model call (live runs), or the extractive constructor (offline study). |
| Orchestrator policy not specified | Deterministic: remaining gap per objective, halved while a targeted objective fails to respond, raised after a regression. |
| Stops when the utility changes by less than a threshold | Same, after two consecutive quiet iterations; returns the best claim seen. |
| About 1,000 PatentsView patents, 100 iterations | HUPD; 24 patents and 20 iterations for the live run, 3,265 for the offline study. |
