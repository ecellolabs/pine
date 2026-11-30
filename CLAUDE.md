# PINE (Page-Index Navigation with Evidence-grounding) — working notes for Claude Code

Beyond Flat Retrieval: Hierarchical Index Navigation for Grounded Multi-Page Document
Question Answering. Multi-page DocVQA dataset pipeline (atria-core based) plus the
**grounded agentic DocQA pipeline** from the FYP proposal "Grounded Multi-Page Document QA with
Indexed Agentic Orchestration" (NUST SEECS, Talal Majeed & Momena Akhtar).

Renamed on 7 Oct 2026 from `pipeline-v2` (package `pipeline_v2`) to `pine`; imports are
`from pine...` and the distribution name in `pyproject.toml` is `pine`.

## Setup

```bash
uv sync                      # Python 3.13, installs docling + rapidocr + pymupdf too
uv run hf auth login         # only needed for gated datasets (slidevqa)
./ci/run_checks.sh           # mypy + ruff + pytest; must pass before pushing
```

Secrets go in the environment, never in files: `OPENROUTER_API_KEY` (or
`QWEN_API_KEY` + `QWEN_API_URL` for a vLLM server). Nothing under `samples/`
ever contains the key.

## Layout

| Path | Purpose |
|---|---|
| `src/pine/datasets/` | atria-core dataset loaders (`mmlongbench_doc`, `mpdocvqa`, `slidevqa`) |
| `src/pine/parsers/docling.py` | remote Docling API transform (cluster) |
| `src/pine/models/qwen.py` | OpenAI-compatible VLM client used by the B0 baseline |
| `src/pine/sampling.py` | `--max-samples` parsing: integer **or** sample-set name (`s0` -> `sample_sets/s0.json`) |
| `src/pine/agent/` | the agent, built on **Pydantic AI**: `llm` (provider model + cache + trace), `schemas` (typed outputs), `parser` (Docling+RapidOCR), `index` (PageIndex-style tree), `locate` (deterministic region locator: figure/table caption resolution + BM25 over pages and sections; also the navigator's search corpus), `planner` (agent with the `locate_regions` tool), `orchestrator` (`Agent` with `@agent.tool` tools, `final_answer` output tool, driven with `agent.iter`), `verifier` (ledger + quote check), `scoring` (official MMLongBench-Doc rules), `judge` (LLM answer extraction and LLM judge over saved answers; prompts in `agent/prompts/`), `baseline` (document-in-the-prompt baselines, no agent), `runner`, `visual_samples` (HTML page) |
| `usage/0N_*.py` | stateless CLI stages (00 dataset, 01 Docling preprocess, 02 agent, 03 visual page; `B0_evaluation.py` is the single-pass VLM baseline, not a stage); `02_agent_qa.py` runs the agent (full dataset or a selection), `03_visual_samples.py` builds the visual-samples page; `04_judge.py` rescores the saved answers of any batch or baseline folder with an LLM (no model rerun), `B1_mmlongbench_baseline.py` runs the document-in-the-prompt baselines |
| `sample_sets/*.json` | named, exact lists of (doc_id, question) so an experiment is replicable |
| `src/pine/training/vidore.py`, `usage/05_training.py` | STaR data from ViDoRe V3 (the 5 English-document subsets): English short-answer questions on one PDF, 10 candidate pages (gold + BM25 distractors; ~15% unanswerable with the gold pages removed), gold sentence rewritten to MMLongBench short form by a Qwen model (`--api-url` for vLLM). Writes `data/vidore_v3/` (git-ignored): `star_train.jsonl`, `star_dev.jsonl` (dev = ~10% of documents), `manifest.json` |
| `src/pine/training/star.py`, `training/chat.py`, `usage/06_star_sample.py` | STaR sampling: the exact direct-mode prompt (`direct.prompt_parts`), K thinking samples with their reasoning (OpenRouter `reasoning`, vLLM `reasoning_content` or inline), each final answer scored by the official rules when they pass fully, otherwise by the LLM judge (`--judge-model`, default gpt-oss-120b; `--judge-all` judges every sample; `scored_by` says which decided), a gold-page hint pass for answerable misses. `--k 1 --no-rationalize --split dev` is the base-model evaluation. Writes `<data-dir>/star/<split>_<tag>.jsonl` (resumable) and `.manifest.json` (judge and rule accuracy, pass@k, status counts, cost) |
| `src/pine/training/sft.py`, `usage/07_star_sft.py` | SFT set in ms-swift format from the chosen STaR samples: user turn = the direct-mode prompt with `<image>` tags (never the hint), assistant turn = `<think>\n…\n</think>\n\n<answer>` (`--answer-source model|gold`); writes `<data-dir>/sft/<name>/` (`train.jsonl`, `images/`, `manifest.json` with estimated lengths) |
| `src/pine/training/overlap.py`, `usage/05b_overlap.py` | ViDoRe vs MMLongBench-Doc document overlap by text (sampled word 8-grams, containment); writes `<data-dir>/mmlongbench_overlap.json` whose `exclude` list feeds `05_training.py --exclude-docs` |
| `train/` | LoRA SFT of Qwen3.5-9B with ms-swift (`sft_lora.sh`) and the RunPod/serving guide (`README.md`); on the DFKI cluster: `setup_swift_image.sh` (ms-swift container image, once), `run_train_cluster.sh` (training on one 80 GB GPU), `eval_star_cluster.sh` (an adapter on star_dev), `mmlongbench_shard_cluster.sh` (one shard of a direct-mode MMLongBench run with an adapter as answer model). Each GPU script cancels its server job when done. Not part of the `pine` package (own Python 3.12 env with torch) |
| `tests/` | pytest; `ci/` the check scripts |

## Replicating the reference experiment (sample set `s0`)

```bash
OPENROUTER_API_KEY=sk-or-... uv run usage/02_agent_qa.py mmlongbench_doc --max-samples s0
uv run usage/03_visual_samples.py agent_runs        # -> agent_runs/visual_samples.html
```

Every invocation writes one **batch folder** `agent_runs/<selection>_<YYYY-MM-DD>[_<n>]/`
(`s0_2026-10-08`; a second run of the same selection on the same day becomes
`s0_2026-10-08_2`; integer selections give `first3_…`, the full dataset `full_…`;
`--batch-name` overrides). The batch folder holds `<run_id>/00_input … 06_evaluation`,
`run.log`, `llm_calls.jsonl`, `cost.json`, `summary.md` per question, `manifest.json`
(batch name, start time, exact command, settings, per-run scores) and
`visual_samples.html` (self-contained, first 20 runs). The three `s0` samples cost
about $0.01 in total on OpenRouter.

**Cache rule.** The LLM response cache lives inside the batch folder
(`<batch>/.cache/llm`), so a new invocation never replays an earlier batch: every
batch shows the model's live behaviour. The old rule still applies whenever a cache is
reused on purpose (`--batch-name` pointing at an existing batch, or `--cache-dir`):
reset it before evaluating model behaviour, keep it only for pure rebuilds (HTML,
parser-only changes). Quote the expected cost to the user before any run that misses
the cache.

`usage/03_visual_samples.py agent_runs` rebuilds the page for the **newest** batch;
pass a batch folder to pick one. The page groups the agent loop per round
(planner → orchestrator → verifier), shows the exact system/user prompt of every model
call (index, planner, navigator turns, vision inspections, verifier), lists all calls in
execution order and prints `run.log`, whose lines carry `module.py:function`.

`--max-samples` decides the scope: omitted = the **full** dataset; integer `N` =
the first N documents (add `--questions-per-doc K` to limit questions per
document); a name such as `s0` = exactly the samples in `sample_sets/s0.json`.
Shipped sets: `s0` (3 reference samples, ~$0.01), `s1` (RAPTOR figure question only),
`s2` (`s0` + 7 documents picked for diversity: all 7 document types, every evidence source
and answer format, two image-only decks, two unanswerable questions, 17-76 pages per
document, 287 pages in total, ~$0.10 per batch).
`s5` (40 questions on 10 PDFs for the oracle-evidence runs of E11: each sample also carries `oracle_pages`,
the gold pages or, for the 9 unanswerable questions, a near-miss decoy; run with `usage/B2_oracle.py`).
To define a new replicable set, copy `sample_sets/s0.json`, change `name`, list
the exact `doc_id` (PDF file name) and verbatim `question` text, then use
`--max-samples <name>`. The visual page is for inspection of a few runs; for a
full run read `manifest.json` and the per-run `06_evaluation/result.json`.

Models: text roles default to `qwen/qwen-2.5-7b-instruct`, page images to
`qwen/qwen3-vl-8b-instruct` (Qwen2.5-VL-7B-Instruct is not served on OpenRouter;
on the cluster pass `--vision-model Qwen/Qwen2.5-VL-7B-Instruct --api-url http://<node>:<port>/v1`).

## Analysing an agent_runs folder

Pick the batch (`agent_runs/<selection>_<date>[_n>]/`, see its `manifest.json`), start with
`<batch>/<run>/summary.md`, then:

- parser issues -> `01_parser/page_stats.json` (`flag` per page, Docling vs native chars)
- index issues -> `02_index/index.json` (`hierarchy_attempts`, `hierarchy_fallback_used`, `validation_problems_final`), `outline.md`
- orchestration / tool calling -> `04_orchestrator/trace_round1.jsonl`, `anomalies_round1.json`, `tool_results/`, `images_viewed/`
- grounding -> `05_evidence_verifier/verification_round1.json` (`quote_checks`, `llm_verdict`, `decision`)
- score -> `06_evaluation/result.json` (`score_official_rule`, `cited_page_hit`, `gold_page_visited_by_agent`)
- cost/latency -> `cost.json`, `llm_calls.jsonl` (each record has `step`, `round`, `purpose`, the full request messages and the response)
- execution order -> `run.log` (`timestamp | level | stepN.name | module.py:function | message`; first line is the driver command)

Slash commands in `.claude/commands/`: `/run-agent`, `/visual-samples`, `/analyze-runs`.

## Agent framework: Pydantic AI

Every model interaction goes through `pydantic_ai.Agent`; keep it that way when extending:

- Outputs are typed (`agent/schemas.py`) and delivered as tool calls (`ToolOutput`): the 7B
  models echo JSON schemas when asked for prompted JSON, so `PromptedOutput` is avoided.
  The navigator's output tool is `final_answer`; its only gate (an `@agent.output_validator`)
  is that an *answered* final needs a ledger entry. Abstentions are never bounced: there is no
  minimum-page rule. The planner is a search strategy (queries, sections, visual or not); it has
  no abstain field. Candidate regions are **not inferred from section titles**: the planner's
  `locate_regions` tool (`agent/locate.py`, `RegionLocator`) resolves "Figure N"/"Table N" to the
  page whose Docling caption carries it and ranks pages/sections with BM25 for free-text queries;
  `run_planner` then re-runs the locator in code and merges it (reference sections and pages
  first) so `candidate_sections` / `anchor_pages` are right even if the 7B model skipped the tool.
  The navigator's prompt shows the same figure-aware outline and opens `anchor_pages` first.
  Locator output is written to `03_planner/locate_round{N}.json` and shown on the visual page.
  Validation failures are retried by Pydantic AI (`retries=`); structural checks live in
  `@agent.output_validator` functions that raise `ModelRetry` (see the hierarchy validator).
- Tools are `@agent.tool` functions taking `RunContext[NavDeps]`; the docstring is the tool
  description. A tool rejects bad input by raising `ModelRetry` (e.g. a non-verbatim quote).
- Models are built once per step with `agent.llm.traced_model(...)`: a `WrapperModel` that adds
  the sha256 response cache, `llm_calls.jsonl` tracing and cost accounting (OpenRouter cost via
  `OpenRouterModel`, any OpenAI-compatible server via `OpenAIChatModel`). Set `model.purpose`
  before a run so the trace is readable.
- Budgets use `UsageLimits(tool_calls_limit=...)`; budget/behaviour failures are caught and a
  single forced `FinalAnswer` is requested from the evidence so far.
- Tests never touch the network: `AgentSettings.model_factory` injects `FunctionModel`
  (scripted tool calls) or `TestModel` (schema-valid dummies). See `tests/test_agent_tools.py`.
- `--navigator direct` (`agent/direct.py`) drops the navigator and verifier: the planner's anchor
  pages, topped up from the locator's BM25 ranking to `--answer-pages` (10), go as 896 px images in
  page order to one `--answer-model` call (default `qwen/qwen3.5-9b`) with thinking always on and the
  B1 baseline's prompt, so it differs from B1 only in which pages are sent. Output lands in
  `04_orchestrator/` (`final_round1.json`, `images_viewed/` = the pages sent); the verifier decision is
  `DIRECT` and `gold_page_visited_by_agent` is the gold page's recall in those pages.

## Scoring (step 6)

- Without `--judge-model` the score is the rule-based port of the official scorer
  (`agent/scoring.py`, `score_source: rules`).
- With `--judge-model` (any OpenAI-compatible endpoint, `--judge-api-url` defaults to the agent's) the
  LLM judge scores each final answer inside step 6: `result["score"]` is the judge's verdict
  (`score_source: llm_judge`), `result["score_official_rule"]` keeps the rule-based score for audit, and
  `result["judge"]` has the verdict, extracted answer and reason. If a judge call fails the run falls back
  to the rule-based score and says `rules_fallback`. `--judge-mode extract` uses the official GPT-4o
  extraction prompt followed by the rules instead (`agent/prompts/`, Apache-2.0 notice there).
- Use a judge that is not the model being scored. `usage/04_judge.py` rescoring saved answers from older
  runs without rerunning anything; the manifest, summary and visual page report `score`.
- **Project judge: gpt-oss (open weights), not Opus.** We score with `openai/gpt-oss-120b`, so results are
  reproducible with open models and need no `ANTHROPIC_API_KEY`. It is a reasoning model: give it a bigger
  reply budget and a low effort. Inside a run (same OpenRouter key as the agent):
  `--judge-model openai/gpt-oss-120b --judge-max-tokens 2000 --judge-extra-body '{"reasoning_effort": "low"}'`
  (on a vLLM server also pass `--judge-api-url http://<node>:<port>/v1`). To rescore saved answers without
  rerunning the agent: `uv run usage/04_judge.py <batch> --api-url https://openrouter.ai/api/v1 --model openai/gpt-oss-120b --max-tokens 2000 --extra-body '{"reasoning_effort": "low"}'` (key from `$OPENROUTER_API_KEY`).
  The `claude-*` judge path stays in the code but is not used for reported numbers; scores from different
  judges are not comparable, so re-score older batches with gpt-oss before comparing them.

## Conventions

- Stages are stateless: read from disk, write to disk, idempotent (skip existing outputs).
- Library code in `src/pine/` never parses CLI args; drivers live in `usage/`.
- Keep prompts and schemas in `agent/*.py` stable: the LLM cache is keyed on the exact
  request (messages + tool schemas + settings), so changing one invalidates cached (free) replays.
- Run `./ci/run_checks.sh` before committing; `ruff format src` fixes formatting.
- Commits and pull requests carry no AI attribution: no `Co-Authored-By` trailer, no
  "Generated with" footer. Author is the person running the session.
- Do not commit `agent_runs/` (PDF copies, CC BY-NC benchmark text) or any key.
