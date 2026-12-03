# ForgeAI – The Agent That Builds Agents 
**ForgeAI** is an autonomous agent-building factory that takes a plain-paragraph brief and a folder of source documents, interviews the requester (interactively or unattended), verifies document groundability, synthesizes a validated declarative agent definition, auto-generates at least 20 document-backed evaluation cases, scores the agent with a bias-defended hybrid judge, applies up to 3 targeted Critic–Optimizer improvements, and ships a runnable agent alongside an honest quality report.

---
demo vedio : https://drive.google.com/file/d/1YRMZubDZAM80OzXnVyZmvOlH-l7VOLrI/view?usp=sharing
---

## Architecture

ForgeAI uses a deterministic Python pipeline (`forgeai/core/orchestrator.py`) communicating through strict Pydantic v2 contracts (`forgeai/core/schemas.py`):

1. **Intake Interviewer (`forgeai/agents/intake.py`)**: Reads the brief and inspects documents. Supports `--interactive` (at most 5 clarifying CLI questions) and `--unattended` (non-blocking inference with explicit assumption logging).
2. **Groundability Guard (`forgeai/agents/groundability.py`)**: Checks brief requirements against extracted document evidence before agent generation. Halts completely ungroundable briefs (`UNGROUNDABLE`) or routes unsupported sub-topics into `must_refuse_topics` (`PARTIALLY_GROUNDED`).
3. **Agent Generator (`forgeai/agents/generator.py`)**: Emits a declarative `AgentDefinition` JSON (system prompt, instructions, retrieval parameters, output contract, refusal policy, and minimal tool permissions validated against `ToolRegistry`).
4. **Controlled Tool Registry (`forgeai/core/registry.py`, `forgeai/tools/`)**:
   - `csv_lookup`: Row/column search restricted to authorized CSV files inside `docs_dir`.
   - `calculator`: Safe AST-based arithmetic evaluator (no `eval`/`exec`).
   - `public_weather_api`: Keyless Open-Meteo weather lookup restricted to Open-Meteo endpoints.
   - `current_date`: UTC and local ISO date/time lookup.
5. **Document Ingestion & Hybrid Retrieval (`forgeai/ingestion/`)**: Parses PDF (`pypdf`), CSV, TXT/MD, and DOCX (`python-docx`) preserving page/row metadata, chunks with configurable size/overlap, and retrieves using local BM25 + TF-IDF cosine hybrid scoring.
6. **Eval Generator (`forgeai/agents/eval_generator.py`)**: Auto-generates $\ge 20$ evaluation cases directly from the source documents (supported, paraphrased, multi-doc, out-of-scope/refusal, ambiguous, edge cases) using committed prompts in `prompts/eval_gen/`.
7. **Bias-Defended Judge (`forgeai/agents/judge.py`, `forgeai/evaluation/`)**: Combines deterministic verification (citation validity, fabricated-filename checks, key-fact token overlap, refusal pattern matching, format compliance) with pointwise LLM-as-Judge scoring to defend against position, self-preference, and verbosity biases.
8. **Critic–Optimizer (`forgeai/agents/critic_optimizer.py`)**: Classifies failures (`retrieval_miss`, `prompt_defect`, `hallucination`, `wrong_refusal`), applies a single surgical patch per iteration (maximum 3 iterations, never full regeneration), reverts regressions, and logs diffs and before/after scores.
9. **Honest Reporting (`forgeai/agents/reporting.py`)**: Emits `FinalReport` JSON and Markdown detailing initial/per-iteration/final scorecards, corrected cases, remaining failed cases, refusal metrics, and explicit limitations.
10. **Generic Agent Runtime & Chat Runner (`forgeai/core/runner.py`)**: Executes any validated `AgentDefinition` JSON interactively via `python -m forgeai chat --agent <path>`.

---

## Technology Stack

- **Backend & Orchestration:** Python 3.11+, Pydantic v2, PyYAML, Typer, Rich
- **LLM Integration:** Ollama REST API (`qwen2.5:3b` default) & OpenAI-compatible endpoints via `httpx`
- **Document Parsing & Retrieval:** `pypdf`, `python-docx`, `rank-bm25`, `scikit-learn` (TF-IDF)
- **Web Application:** FastAPI, Uvicorn, Jinja2, Server-Sent Events (SSE), SQLite, ReportLab (PDF export)
- **Testing:** `pytest`, `pytest-mock`, Playwright (Chromium)

---

## Folder Structure

```text
Project/
├── forgeai/
│   ├── __main__.py
│   ├── cli.py                  # Typer CLI (doctor, run, evaluate, chat, report)
│   ├── config.py               # YAML + .env configuration loader
│   ├── agents/                 # Intake, Groundability, Generator, EvalGen, Judge, Critic, Reporting
│   ├── core/                   # Schemas, Orchestrator, Registry, Runner, Exceptions, Logging
│   ├── providers/              # Ollama & OpenAI-compatible LLM providers + JSON repair
│   ├── tools/                  # csv_lookup, calculator, public_api, current_time
│   ├── ingestion/              # PDF/CSV/TXT/DOCX loader, chunker, hybrid BM25+TF-IDF retriever
│   └── evaluation/             # Deterministic metrics, evaluator, scorecard
├── prompts/                    # Committed generation, judge, critic, and synthesis prompts
├── demos/
│   ├── hr_policy/              # Demo A brief, synthesis script, synthetic PDFs
│   └── ship_spares/            # Demo B brief, synthesis script, synthetic CSV + supplier PDFs
├── scripts/
│   ├── generate_all_demos.py   # Reproducible synthesis runner
│   └── check_environment.py
├── config/default.yaml
├── generated/                  # Generated agent definitions & run outputs
├── evaluations/                # Generated eval datasets, scorecards, iteration histories
├── reports/                    # Final Markdown & JSON quality reports
├── logs/                       # Structured logs and JSONL event traces
├── tests/                      # Pytest unit, integration, and real-LLM smoke tests
├── .env.example
├── .gitignore
├── requirements.txt
└── pyproject.toml
```

---

## Installation

```bash
# 1. Create and activate virtual environment (Python 3.11+ / 3.12 recommended)
uv venv .venv --seed
# or: python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy environment template (optional)
cp .env.example .env
```

---

## Model & Ollama Setup

ForgeAI defaults to **Ollama** running locally with `qwen2.5:3b` for both generation and Judge evaluation.

```bash
# Install Ollama (Linux)
curl -fsSL https://ollama.com/install.sh | sh

# Start Ollama server and pull the default model
ollama serve &
ollama pull qwen2.5:3b

# Verify ForgeAI sees the runtime and model
python -m forgeai doctor
```

### Alternative: OpenAI-Compatible API
Configure `.env` (never hardcode API keys):
```env
FORGEAI_PROVIDER=openai_compatible
FORGEAI_OPENAI_BASE_URL=https://api.openai.com/v1
FORGEAI_OPENAI_API_KEY=your-key-here
FORGEAI_MODEL=gpt-4o-mini
FORGEAI_JUDGE_MODEL=gpt-4o-mini
```

---

## Configuration

Defaults live in `config/default.yaml` and can be overridden via environment variables in `.env`:
- `FORGEAI_PROVIDER`: `ollama` (default) or `openai_compatible`
- `FORGEAI_MODEL` / `FORGEAI_JUDGE_MODEL`: model names
- `FORGEAI_TEMPERATURE` (`0.2`) / `FORGEAI_JUDGE_TEMPERATURE` (`0.0`)
- `FORGEAI_MAX_ITERATIONS` (`3`, hard-capped at 3)
- `FORGEAI_PASS_THRESHOLD` (`0.80`)
- `FORGEAI_MIN_EVAL_CASES` (`20`)

---

## Web Application (Browser UI)

ForgeAI includes a full FastAPI + Jinja2 web interface integrated directly with the existing backend pipeline, SQLite persistence, and SSE real-time progress streaming:

```bash
# Start the web application (default: http://127.0.0.1:8000)
.venv/bin/python -m forgeai.web
# or convenience script:
.venv/bin/python scripts/start_web.py
```

Open **http://127.0.0.1:8000** in your browser to access:
- **Dashboard**: Overview metrics, model status, recent projects/agents/reports, and quick demo launchers.
- **Create Agent**: 6-step interactive workflow (drag-and-drop uploads, brief definition, 1-by-1 Intake Interviewer chat, visual Groundability review, editable Human Approval checkpoint, and live 9-stage SSE generation monitor).
- **My Agents**: View definitions, inspect evaluations, launch chat, download JSON, or delete agents.
- **Evaluation Center**: Iteration improvement chart, Critic–Optimizer history, and per-case trace/evidence inspector.
- **Generated Agent Chat**: Streaming chat interface with conversation history, source citation badges, expandable retrieved evidence, tool-execution indicators, and refusal alerts.
- **Demonstrations**: Ready-to-run HR Policy Assistant and Ship-Spares Procurement Assistant.
- **Reports**: Preview and download Requirements, Groundability, Agent Definition, Eval Dataset, Scorecards, Optimization History, and Final Reports (JSON, Markdown, PDF).
- **Settings**: Configure provider, endpoints, models, masked server-side API key, thresholds, max iterations, and dark/light theme.

---

## Running the CLI

```bash
# Help
python -m forgeai --help

# Check local model & environment health
python -m forgeai doctor

# Run factory interactively (up to 5 clarifying questions)
python -m forgeai run --brief demos/hr_policy/brief.txt --docs demos/hr_policy/documents --interactive

# Run factory unattended (for automated / unseen brief evaluation)
python -m forgeai run --brief /path/to/unseen/brief.txt --docs /path/to/unseen/documents --unattended

# Evaluate an existing generated agent definition
python -m forgeai evaluate --agent generated/<run_id>_agent.json

# Chat with any generated agent
python -m forgeai chat --agent generated/<run_id>_agent.json

# View the latest honest quality report
python -m forgeai report --latest
```

---

## Running Both Demonstrations

First, regenerate the synthetic demo documents if needed (already committed/generated via `scripts/generate_all_demos.py`):
```bash
python scripts/generate_all_demos.py
```

Ensure `python -m forgeai doctor` reports `READY`, then run both demonstrations end-to-end:

```bash
# Demo A: HR Policy Assistant
python -m forgeai run \
  --brief demos/hr_policy/brief.txt \
  --docs demos/hr_policy/documents \
  --unattended \
  --run-id demo_hr_policy

# Demo B: Ship-Spares Procurement Assistant
python -m forgeai run \
  --brief demos/ship_spares/brief.txt \
  --docs demos/ship_spares/documents \
  --unattended \
  --run-id demo_ship_spares

# Launch interactive chat with either generated agent
python -m forgeai chat --agent generated/demo_hr_policy_agent.json
python -m forgeai chat --agent generated/demo_ship_spares_agent.json
```

---

## Running Tests

ForgeAI strictly separates offline mocked tests from live LLM tests:

```bash
# Run offline unit & mocked E2E integration tests
pytest -v -m "not real_llm"

# Run full suite (real_llm test skips automatically if Ollama is unavailable)
pytest -v
```

---

## Viewing Reports

Generated reports are written to `reports/<run_id>_report.md` and `reports/<run_id>_report.json`.
```bash
python -m forgeai report --latest
python -m forgeai report --run-id demo_hr_policy
```

---

## API Documentation

When the web server is running (`python -m forgeai.web`), FastAPI automatically serves interactive API documentation:
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`

---

## Security Considerations

- **Upload Validation:** Server-side extension allowlist (`.pdf`, `.csv`, `.txt`, `.md`, `.docx`), 15 MB per-file / 50 MB per-project limits, filename sanitization, and path-traversal protection.
- **Tool Sandboxing:** `csv_lookup` is scoped strictly to authorized files inside `docs_dir`; `calculator` uses safe AST evaluation (no `eval`/`exec`); `public_weather_api` restricts requests to Open-Meteo endpoints.
- **Credential Protection:** API keys are stored server-side and masked in all UI/API responses; `.env` is excluded from Git.
- **Prompt Injection Defense:** Retrieved document chunks are delimited as untrusted factual data inside `AgentRuntime`.

---

## Known Limitations

- **Live LLM Dependency:** Live end-to-end demo execution requires an active Ollama instance (`qwen2.5:7b` or configured model) or an OpenAI-compatible API key. When no model server is reachable, ForgeAI reports the missing dependency honestly via `doctor` / `ModelUnavailableError` rather than fabricating evaluation results.
- **Local Hybrid Retrieval:** Uses BM25 + TF-IDF cosine similarity without external vector DBs or multi-GB PyTorch embedding models, prioritizing reproducibility and lightweight deployment; heavy semantic paraphrasing relies on hybrid overlap and `top_k` tuning.
- **Synthetic Demo Documents:** All documents in `demos/` are synthetic test fixtures generated by committed scripts and are not real corporate or supplier policies.
