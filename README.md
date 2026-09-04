# RAG Eval Suite

A pluggable evaluation harness for RAG (retrieval-augmented generation) systems. It generates a synthetic golden test set from a source document, then scores any RAG pipeline against those goldens on **contextual recall**, **answer relevancy**, and **faithfulness** — the three questions that matter most when a chatbot answers from retrieved context: *did retrieval surface enough of the right information, did the model actually answer the question, and did it stick to what the context supports rather than hallucinating?*

Built to evaluate [Dunk Bot](https://github.com/keanulim/thp-rag), a RAG chatbot that answers vertical-jump training questions from YouTube coaching transcripts — but the pipeline under test is pluggable, so it can score any RAG system that exposes a `question -> answer` function.

## Why

Manually spot-checking a RAG chatbot's answers doesn't scale, and it's easy to miss regressions when you change a prompt, swap models, or re-chunk your data. This gives a repeatable, quantitative way to catch two failure modes that matter most in a RAG system: **retrieval failures** (the right information was never surfaced) and **generation failures** (the model said something the retrieved context doesn't support). Rerun it after any change to the retrieval or prompting logic and diff the scores.

## How it works

**1. Generate goldens (`rag_eval/extractor.py`)**

Feed it a source-of-truth PDF (e.g. a training guide covering the same material the chatbot is meant to know). It samples the PDF a few pages at a time and hands each chunk to [DeepEval's `Synthesizer`](https://deepeval.com), which uses an LLM to generate realistic questions from that text — and "evolves" them (rephrasing, adding reasoning steps, combining ideas) so the test set isn't just verbatim recall of the source. Each golden ships with an `expected_output`, i.e. what a correct answer should say.

**2. Audit the pipeline (`rag_eval/auditor.py`)**

For each golden question, it queries the RAG pipeline under test, then scores the response with three DeepEval metrics, all judged by an LLM (Gemini):

| Metric | Question it answers | Catches |
|---|---|---|
| **Contextual Recall** | Did retrieval pull in enough of the information needed to fully answer, compared to the expected answer? | Retrieval gaps — the answer is missing because the right chunk was never found |
| **Answer Relevancy** | Is the generated answer actually on-topic and responsive to the question? | Non-answers, padding, drifting off-topic |
| **Faithfulness** | Is every claim in the answer actually backed by the retrieved context? | Hallucination — the model saying something plausible but unsupported |

Results (per-case scores + the judge's written reasoning for each) are written to a JSON report.

Both stages use the same Gemini wrapper (`rag_eval/judge.py`) — one small adapter class makes Gemini usable as DeepEval's judge/generator LLM everywhere DeepEval expects one.

## Architecture

The pipeline under test is not hardcoded. `rag_eval/pipeline.py` defines the interface every pipeline must satisfy — a callable that takes a question and returns `{"answer": str, "context": list[str]}` — plus a small name -> adapter registry. `rag_eval/adapters/thp_rag.py` is the adapter for Dunk Bot, wired up via `THP_RAG_PATH` rather than an assumed folder layout. Evaluating a different RAG system means writing one small adapter file and registering it — the extractor, judge, metrics, retry logic, and CLIs are all pipeline-agnostic.

```
rag_eval/
├── pipeline.py       # RAGPipeline interface + adapter registry
├── judge.py          # Gemini wrapped as a DeepEval-compatible LLM
├── extractor.py       # PDF -> synthetic golden test set (CLI)
├── auditor.py          # golden test set -> scored report (CLI)
├── retry.py           # exponential backoff for judge-model rate limits
└── adapters/
    └── thp_rag.py     # adapter for Dunk Bot (the system under test)
```

## Usage

```bash
uv sync   # or: pip install -e .

cp .env.example .env
# fill in GOOGLE_API_KEY, and THP_RAG_PATH if using the thp_rag adapter
```

Generate a golden test set from a source PDF:

```bash
uv run rag-eval-extract path/to/source.pdf --output-dir results
```

Run the audit against a pipeline (defaults to the `thp_rag` adapter):

```bash
uv run rag-eval-audit --goldens results/goldens.json --output results/audit_report.json
```

Both commands are configurable — `--judge-model`, `--threshold`, `--cooldown` (seconds between cases, to stay under judge-model rate limits), and for the extractor `--pages-per-context`, `--max-goldens-per-context`, `--num-evolutions`. Run either with `--help` for the full list.

> The `thp_rag` adapter imports Dunk Bot's `query_rag()` directly (it isn't served over an API), so it needs Dunk Bot's own dependencies importable in the same environment — easiest is running `rag-eval-audit` with Dunk Bot's venv Python.

## Tech stack

- [DeepEval](https://deepeval.com) — metrics (Contextual Recall, Answer Relevancy, Faithfulness) and synthetic golden generation
- Google Gemini — judge/generator LLM behind both stages
- `pypdf` — source document parsing

## Possible extensions

- Additional metrics (Contextual Precision, a dedicated Hallucination metric) for a fuller picture of retrieval quality vs. generation quality
- A checked-in sample report + a small script to render it as a chart, so results are visible without API keys
- CI that runs the non-LLM logic (PDF chunking, report formatting, adapter loading) on every push
