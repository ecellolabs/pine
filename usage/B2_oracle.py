"""B2 oracle evidence: answer from the gold pages only, comparing reasoning strategies (E11).

Retrieval is out of scope: each question is sent with its ``oracle_pages`` from an oracle
sample set (gold pages; a hard decoy for unanswerable questions). ``--variant`` picks the
reasoning strategy (see ``pine.agent.oracle``).

    # free dry run: renders every page and prints the plan, no model calls
    uv run usage/B2_oracle.py --variant direct --dry-run

    # local Qwen3.5-4B on llama.cpp (start the server first, see E11 README)
    uv run usage/B2_oracle.py --variant direct --backend local \
        --api-url http://127.0.0.1:8080/v1 --model qwen3.5-4b

    # OpenRouter reference (Qwen3.5-9B, no 4B is served there), key from $OPENROUTER_API_KEY
    uv run usage/B2_oracle.py --variant think --backend openrouter --model qwen/qwen3.5-9b --workers 8

Re-running the same command resumes: finished questions are skipped, errored ones retried.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from pine.agent.judge import make_judge_chat
from pine.agent.oracle import (
    VARIANTS,
    OracleSettings,
    load_oracle_specs,
    make_chat,
    run_oracle,
    summarize_oracle,
)

E11 = Path("../experiments/sample-runs/E11_2026-11-30_oracle-evidence-4b")
CALLS = {"direct": 1, "think": 1, "cot": 1, "extract": 2, "verify": 2}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sample-set", default="s5", help="Sample-set name or path.")
    p.add_argument("--pdf-dir", type=Path, default=E11 / "artifacts" / "pdfs")
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument(
        "--backend", choices=["ollama", "local", "openrouter"], default="ollama"
    )
    p.add_argument(
        "--api-url", default=None, help="Default: llama.cpp on :8080 or OpenRouter."
    )
    p.add_argument(
        "--api-key", default=None, help="Default: $OPENROUTER_API_KEY for openrouter."
    )
    p.add_argument("--model", default="qwen3.5:4b")
    p.add_argument(
        "--max-side", type=int, default=896, help="Longest page-image side (px)."
    )
    p.add_argument("--n-samples", type=int, default=5, help="Votes for --variant sc.")
    p.add_argument("--think-tokens", type=int, default=6000)
    p.add_argument("--answer-tokens", type=int, default=600)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--limit", type=int, default=None, help="Only the first N questions."
    )
    p.add_argument(
        "--judge-model", default=None, help="e.g. openai/gpt-oss-120b (OpenRouter)."
    )
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument(
        "--first-from",
        type=Path,
        default=None,
        help="verify: reuse first answers from a finished think run's results.jsonl.",
    )
    p.add_argument(
        "--dry-run", action="store_true", help="Render pages and print the plan only."
    )
    a = p.parse_args()

    specs = load_oracle_specs(a.sample_set, a.pdf_dir)
    if a.limit:
        specs = specs[: a.limit]
    if a.first_from:
        first = {}
        for line in a.first_from.read_text().splitlines():
            if line.strip() and (r := json.loads(line)).get("error") is None:
                first[r["run_id"]] = r["raw_answer"]
        specs = [x for x in specs if x.run_id in first]
        for x in specs:
            x.extra["first_answer"] = first[x.run_id]
    missing = [x.doc_id for x in specs if not x.pdf_path.exists()]
    if missing:
        sys.exit(f"PDF not found for {len(missing)} question(s), e.g. {missing[0]}")

    tag = a.model.split("/")[-1].replace(":", "-")
    name = f"{tag}_{a.variant}" + (f"{a.n_samples}" if a.variant == "sc" else "")
    if a.max_side != 896:
        name += f"_px{a.max_side}"
    out_dir = a.out_dir or E11 / "runs" / name
    calls = a.n_samples if a.variant == "sc" else CALLS[a.variant]
    pages = sum(len(x.pages) for x in specs)
    print(
        f"{len(specs)} questions, {pages} page images, {calls} call(s) each -> {out_dir}"
    )

    if a.dry_run:
        from pine.agent.baseline import render_pages

        kb = 0
        for x in specs:
            kb += (
                sum(
                    len(u)
                    for u in render_pages(x.pdf_path, x.pages, a.max_side).values()
                )
                // 1024
            )
        # Qwen3.5 / Qwen3-VL: 32 px per visual token after the 2x2 merge
        vis = pages * (a.max_side // 32) * int(a.max_side * 0.75 // 32)
        print(
            f"rendered OK ({kb} KB of JPEG); ~{vis * calls:,} visual prompt tokens in total"
        )
        return

    if a.backend == "openrouter":
        url = a.api_url or "https://openrouter.ai/api/v1"
        key = a.api_key or os.getenv("OPENROUTER_API_KEY", "")
        if not key:
            sys.exit("Set OPENROUTER_API_KEY (source ../.env) or pass --api-key")
    elif a.backend == "ollama":
        url, key = a.api_url or "http://localhost:11434/v1", a.api_key or "ollama"
    else:
        url, key = a.api_url or "http://127.0.0.1:8080/v1", a.api_key or "EMPTY"

    s = OracleSettings(
        variant=a.variant,
        max_side=a.max_side,
        n_samples=a.n_samples,
        think_tokens=a.think_tokens,
        answer_tokens=a.answer_tokens,
        workers=a.workers,
    )
    if a.judge_model:
        jkey = os.getenv("OPENROUTER_API_KEY", "")
        s.judge_chat = make_judge_chat(
            "https://openrouter.ai/api/v1",
            jkey,
            a.judge_model,
            600.0,
            False,
            2000,
            {"reasoning_effort": "low"},
        )
    chat = make_chat(url, key, a.model, a.backend)

    def progress(i: int, n: int, r: dict) -> None:
        msg = (
            r["error"][:120]
            if r["error"]
            else f"score={r['score']:.0f} {r['raw_answer'][:50]!r}"
        )
        print(f"[{i}/{n}] {r['run_id'][-20:]} {r['seconds']}s {msg}", flush=True)

    records = run_oracle(specs, s, chat, out_dir / "results.jsonl", progress)
    summary = summarize_oracle(records, len(specs))
    summary.update(
        variant=a.variant,
        model=a.model,
        backend=a.backend,
        max_side=a.max_side,
        command=" ".join(sys.argv),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "command"}, indent=2))


if __name__ == "__main__":
    main()
