<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img src="docs/logo.svg" alt="Graphly" height="64">
  </picture>
</p>

[![tests](https://github.com/Satxam/GRAPHLY-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/Satxam/GRAPHLY-AI/actions/workflows/tests.yml)

**Turn a spreadsheet, CSV or PDF report into a correct, slide-ready chart.** Ask in plain words ("monthly revenue per region"). Graphly picks the chart, computes every number from your table, explains what it shows, and exports an editable PowerPoint slide, a full slide deck or an Excel chart.

## Why it exists

The first version used RAG. It split PDFs into text chunks, retrieved a few, and charted every number a regex could find. Page numbers, years and footnotes ended up on the same bar chart. The charts didn't make sense.

The lesson: **an LLM should decide *what* to chart, never compute or draw it.**

<img src="docs/architecture.svg" alt="Graphly pipeline: your file, extract tables, profile columns, LLM planner (or refuse when data is missing), validator with a repair loop back to the planner, compute with pandas, key findings, outputs" width="100%">

| Step | Module | What it guarantees |
|---|---|---|
| Extraction | `graphly/extraction.py` | Real tables from Excel sheets, CSV and PDF (tables spanning pages are merged; `₹1,200`, `(50)` and `12%` become numbers) |
| Profiling | `graphly/profiler.py` | Each column is typed as number, category, date or text |
| Planning | `graphly/planner.py` | The LLM returns only a JSON spec; it refuses questions the table can't answer instead of substituting columns |
| Validation | `graphly/spec.py` | Columns exist; the chart type fits the data (line needs ordered x, pie ≤ 8 parts of a whole, no unaggregated duplicates…) |
| Execution | `graphly/executor.py` | All aggregation done by pandas: deterministic and testable |
| Findings | `graphly/insights.py` | "North is highest at 90.5k, 26% of the total" is computed by code, not written by the model |
| Export | `graphly/export.py` | Native, editable PowerPoint and Excel charts in the app's palette; multi-slide decks |
| Models | `graphly/llm.py` | Groq by default, with automatic fallback across several keys, models and providers (NVIDIA Nemotron, DeepSeek, any OpenAI-compatible API) |

## Features

- Ask for a chart, or **change the current one** ("make it a bar chart", "only top 3"); filter rows ("solar only", "2024 only").
- Rule-based **suggestions** that work with no API key.
- **Key findings** beside every chart, computed from the chart's data.
- **Slide deck builder:** a title slide plus one slide per chart, each with findings and source.
- **Editable data:** fix an extraction error in the Data tab and every chart uses the fix.
- **Provenance:** every chart and slide names its file, sheet or page.
- **Questions about PDF text** (RAG) for prose that isn't in a table.

## Benchmark

`bench/cases.json` holds 40 questions over 4 datasets (CSV, two-sheet Excel, two-page PDF table), including 7 that the data can't answer. `bench/run.py` compares three systems:

- **rules:** no LLM; always the top rule-based suggestion
- **llm_direct:** one LLM call, no validation or repair
- **graphly:** the full pipeline

First run (Groq, 21 Dec 2026):

| Model | System | Correct | Refused unanswerable |
|---|---|---|---|
| — | rules | 8% (3/40) | 0/7 |
| gpt-oss-120b | llm_direct | 95% (38/40) | 7/7 |
| gpt-oss-120b | graphly | 98% (39/40) | 7/7 |
| gpt-oss-20b | llm_direct | 95% (38/40)* | 7/7 |
| gpt-oss-20b | graphly | 95% (38/40)* | 7/7 |

\* Rescored by hand after a scoring fix. The scorer had rejected `agg: none` where each x value has one row, which draws the same chart as `sum`. Re-run `python bench/run.py --out RESULTS_<model>` for machine-generated numbers. Groq's free tier allows about 100 requests per model per day, and one full run uses about 80.

**What this shows, honestly:**
- Current models are good at choosing charts *when given a typed column profile instead of raw text*. That profile, not a bigger model, is the main fix over the original RAG approach.
- The validator and repair loop were rarely needed on these questions. Their value is as a safety net: they guarantee that no invalid chart reaches the user. The benchmark also exposed a real gap (unaggregated duplicates), which is now a validator rule.
- The remaining misses are ambiguous wording ("how are monthly units spread out") and one over-cautious refusal.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt   # or requirements-core.txt to skip PDF text Q&A
streamlit run app.py
```

Put your key in `.streamlit/secrets.toml` (git-ignored):

```toml
GROQ_API_KEY = "gsk_..."
GROQ_API_KEY_2 = "gsk_..."      # optional extra keys, used when one hits its limit
# NVIDIA_API_KEY = "..."         # optional other providers, used after all Groq keys
# DEEPSEEK_API_KEY = "..."
# GRAPHLY_PROVIDER = "nvidia"    # change which provider is tried first
# GRAPHLY_MODEL = "..."          # override the first provider's model
```

If a key is rate-limited, rejected or unreachable, Graphly moves on to the next key, then to the smaller `gpt-oss-20b`, then to any other provider with a key. The user only sees an error if every option fails.

Without a key, the app still loads files, suggests charts and exports them.

Tests: `pytest -q`. Regenerate the sample files: `python scripts/make_samples.py`.

## Limitations

- PDF extraction reads ruled tables (via pdfplumber). Scanned PDFs and numbers written only in sentences are not charted.
- One table at a time; no joins across sheets yet.
- Findings describe the chart's data; they don't explain causes.
