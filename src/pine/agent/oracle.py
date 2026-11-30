"""Oracle-evidence answering for MMLongBench-Doc (E11): retrieval is out of scope.

The model gets the question plus the *oracle pages* listed in a sample set
(``sample_sets/s5.json``): the gold evidence pages for answerable questions and a
hard decoy (the gold pages of a near-miss sibling question) for unanswerable ones. What
varies is how the model reasons over those pages:

``direct``   one call, short answer, thinking off (the floor)
``think``    one call, native Qwen thinking on
``cot``      one call, thinking off, a structured locate / read / compute / check prompt
``extract``  two calls: (1) transcribe every relevant fact per page, no answer;
             (2) answer from the pages plus those notes
``verify``   two calls: (1) ``think`` answer; (2) check it against the pages, keep, fix,
             or turn it into "Not answerable"
``sc``       ``n_samples`` thinking calls at temperature 0.7, majority vote

Questions, gold answers and scorer are the pipeline's (``pine.agent.scoring``), so the
numbers are comparable with B1 (all pages) and E09 (direct navigator).
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pine.agent.baseline import INSTRUCTION, render_pages
from pine.agent.judge import JudgeChat, score_answer
from pine.agent.scoring import eval_score, extract_answer, pick_score

VARIANTS = ("direct", "think", "cot", "extract", "verify", "sc")

COT_INSTRUCTION = (
    "Answer the question using only the document pages above. Work in four short steps:\n"
    "1. LOCATE: name the page(s) and the exact region (table row, chart, figure, "
    "paragraph) that hold the needed information.\n"
    "2. READ: copy the exact numbers, labels or words you need from that region.\n"
    "3. COMPUTE: do any counting, arithmetic or comparison, showing the working.\n"
    "4. CHECK: does the page really state what the question asks (same entity, year, "
    "group, unit)? If anything the question needs is missing, the answer is Not answerable.\n"
    "Then write one last line exactly in the form 'Final answer: <answer>', where the "
    "answer is as short as possible: a number, a short phrase, or a list written like "
    "[a, b]. If the document does not contain the answer, write 'Final answer: Not answerable'."
)

EXTRACT_INSTRUCTION = (
    "Do not answer the question yet. For each page above, list every fact that could "
    "matter for the question below, one per line as 'p<page>: <fact>'. Copy numbers, "
    "units, labels, legend entries, axis values and names exactly as printed. Count "
    "items one by one when the question asks how many. If a page has nothing relevant "
    "write 'p<page>: nothing relevant'. Finish with one line 'Missing: <what the "
    "question needs that no page shows, or none>'."
)

VERIFY_INSTRUCTION = (
    "A first reader answered the question below from the document pages above.\n"
    "Proposed answer: {answer}\n\n"
    "Check it against the pages: is every part of the question (entity, year, group, "
    "unit, count) actually shown, and is the value right? Reply with one line only:\n"
    "'Final answer: <answer>' keeping the proposed answer if it is supported, "
    "'Final answer: <corrected answer>' if the pages show a different value, or "
    "'Final answer: Not answerable' if the pages do not contain what the question asks."
)

# chat(messages, max_tokens, temperature, thinking) -> reply dict:
#   {"content", "reasoning", "prompt_tokens", "completion_tokens", "finish_reason", "cost"}
ChatFn = Callable[[list[dict[str, Any]], int, float, bool], dict[str, Any]]


@dataclass
class OracleSettings:
    variant: str = "direct"
    max_side: int = 896  # longest side of a page image in pixels
    n_samples: int = 5  # sc only
    think_tokens: int = 6000  # reply budget when thinking
    answer_tokens: int = (
        600  # reply budget without thinking (cot and extract need room)
    )
    workers: int = 1  # 1 for a local server; 8 is fine on OpenRouter
    judge_chat: JudgeChat | None = None
    judge_mode: str = "judge"


@dataclass
class OracleSpec:
    run_id: str
    doc_id: str
    question: str
    gold: dict[str, Any]
    pages: list[int]
    pdf_path: Path
    extra: dict[str, Any] = field(default_factory=dict)


def load_oracle_specs(set_name: str, pdf_dir: Path) -> list[OracleSpec]:
    """The questions of an oracle sample set (``s5`` or a path), with the pages each one is shown."""
    from pine.sampling import SampleSet

    source = SampleSet.load(set_name).source
    assert source is not None
    data = json.loads(source.read_text(encoding="utf-8"))
    return [
        OracleSpec(
            run_id=s["run_id"],
            doc_id=s["doc_id"],
            question=s["question"],
            gold={
                "answer": s["gold_answer"],
                "answer_format": s["gold_answer_format"],
                "evidence_pages": s["gold_evidence_pages_1idx"],
                "evidence_sources": s.get("gold_evidence_sources", []),
            },
            pages=sorted(s["oracle_pages"]),
            pdf_path=pdf_dir / s["doc_id"],
            extra={
                "oracle_kind": s.get("oracle_kind"),
                "e03_qwen35_9b_allpages": s.get("e03_qwen35_9b_allpages"),
            },
        )
        for s in data["samples"]
    ]


def page_content(pages: list[int], images: dict[int, str]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    for p in pages:
        content.append({"type": "text", "text": f"[Page {p}]"})
        content.append({"type": "image_url", "image_url": {"url": images[p]}})
    return content


def user(content: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": [*content, {"type": "text", "text": text}]}]


def final_line(text: str) -> str:
    """The answer after the last 'Final answer:' marker, else the last non-empty line."""
    text = re.sub(r"<\|(?:im_end|endoftext)\|>", "", text)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    m = re.findall(r"final answer\s*[:：]\s*(.+)", text, flags=re.IGNORECASE)
    if m:
        return m[-1].strip().strip("*").strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _norm(a: str) -> str:
    return re.sub(r"[\s$,%*'\"]", "", extract_answer(a).lower())


def majority(answers: list[str]) -> str:
    """Most common answer after light normalisation; ties go to the earliest."""
    kept = [a for a in answers if a.strip()]
    if not kept:
        return ""
    counts = Counter(_norm(a) for a in kept)
    best = max(counts.values())
    return next(a for a in kept if counts[_norm(a)] == best)


def answer_one(
    spec: OracleSpec, s: OracleSettings, chat: ChatFn, images: dict[int, str]
) -> tuple[str, list[dict[str, Any]]]:
    """Final answer text and every model call made for it."""
    pages = page_content(spec.pages, images)
    q = f"\n\nQuestion: {spec.question}"
    calls: list[dict[str, Any]] = []

    def call(msgs: list[dict[str, Any]], think: bool, temp: float, step: str) -> str:
        budget = s.think_tokens if think else s.answer_tokens
        r = chat(msgs, budget, temp, think)
        r["step"] = step
        r["prompt_text"] = msgs[0]["content"][-1]["text"]
        calls.append(r)
        return str(r["content"])

    v = s.variant
    if v == "direct":
        return final_line(
            call(user(pages, INSTRUCTION + q), False, 0.0, "answer")
        ), calls
    if v == "think":
        return final_line(
            call(user(pages, INSTRUCTION + q), True, 0.6, "answer")
        ), calls
    if v == "cot":
        return final_line(
            call(user(pages, COT_INSTRUCTION + q), False, 0.0, "answer")
        ), calls
    if v == "extract":
        notes = call(user(pages, EXTRACT_INSTRUCTION + q), False, 0.0, "extract")
        text = f"Notes taken from these pages:\n{notes}\n\n{COT_INSTRUCTION}{q}"
        return final_line(call(user(pages, text), False, 0.0, "answer")), calls
    if v == "verify":
        # reuse the answer of an earlier ``think`` run when given (saves the slow call)
        first = spec.extra.get("first_answer")
        if first is None:
            first = final_line(call(user(pages, INSTRUCTION + q), True, 0.6, "answer"))
        text = VERIFY_INSTRUCTION.format(answer=first or "(none)") + q
        return final_line(call(user(pages, text), False, 0.0, "verify")), calls
    if v == "sc":
        votes = [
            final_line(call(user(pages, INSTRUCTION + q), True, 0.7, f"sample{i}"))
            for i in range(s.n_samples)
        ]
        return majority(votes), calls
    raise ValueError(f"unknown variant {v!r}; pick one of {VARIANTS}")


def run_one(spec: OracleSpec, s: OracleSettings, chat: ChatFn) -> dict[str, Any]:
    """Answer and score one question. Failures are recorded, not raised."""
    t0 = time.perf_counter()
    rec: dict[str, Any] = {
        "run_id": spec.run_id,
        "doc_id": spec.doc_id,
        "question": spec.question,
        "gold_answer": spec.gold["answer"],
        "gold_answer_format": spec.gold["answer_format"],
        "gold_evidence_pages_1idx": spec.gold["evidence_pages"],
        "gold_evidence_sources": spec.gold.get("evidence_sources", []),
        "pages_sent": spec.pages,
        **spec.extra,
        "error": None,
    }
    try:
        images = render_pages(spec.pdf_path, spec.pages, s.max_side)
        answer, calls = answer_one(spec, s, chat, images)
        extracted = extract_answer(answer) if answer else ""
        rules = eval_score(spec.gold["answer"], extracted, spec.gold["answer_format"])
        judged = (
            score_answer(
                spec.question,
                str(spec.gold["answer"]),
                spec.gold["answer_format"],
                answer,
                s.judge_chat,
                s.judge_mode,
            )
            if s.judge_chat is not None
            else None
        )
        score, source = pick_score(rules, judged, s.judge_mode)
        rec.update(
            raw_answer=answer,
            extracted_answer=extracted,
            score=score,
            score_source=source,
            score_official_rule=rules,
            judge=judged,
            n_calls=len(calls),
            truncated=any(c["finish_reason"] == "length" for c in calls),
            prompt_tokens=sum(c["prompt_tokens"] for c in calls),
            completion_tokens=sum(c["completion_tokens"] for c in calls),
            cost_usd=sum(c.get("cost") or 0.0 for c in calls),
            calls=calls,
        )
    except Exception as exc:  # noqa: BLE001 - one bad question must not stop the batch
        rec["error"] = f"{type(exc).__name__}: {exc}"[:500]
        rec["score"] = rec["score_official_rule"] = 0.0
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    return rec


def run_oracle(
    specs: list[OracleSpec],
    s: OracleSettings,
    chat: ChatFn,
    results_path: Path,
    on_progress: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run every spec not already finished (resumable), appending to ``results_path``."""
    results_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict[str, Any]] = {}
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip() and (r := json.loads(line)).get("error") is None:
                done[r["run_id"]] = r
    todo = [x for x in specs if x.run_id not in done]
    with (
        ThreadPoolExecutor(max_workers=s.workers) as pool,
        results_path.open("a") as out,
    ):
        futures = [pool.submit(run_one, x, s, chat) for x in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            if rec["error"] is None:
                done[rec["run_id"]] = rec
            if on_progress:
                on_progress(i, len(todo), rec)
    return [done[x.run_id] for x in specs if x.run_id in done]


def summarize_oracle(records: list[dict[str, Any]], total: int) -> dict[str, Any]:
    """Accuracy overall, answerable vs unanswerable, by format and evidence source."""

    def acc(rows: list[dict[str, Any]]) -> float | None:
        return (
            round(sum(float(r["score"]) for r in rows) / len(rows), 3) if rows else None
        )

    unans = [r for r in records if r["gold_answer_format"] == "None"]
    ans = [r for r in records if r["gold_answer_format"] != "None"]
    said_na = [r for r in ans if r.get("extracted_answer") == "Not answerable"]
    by_fmt: dict[str, list[dict[str, Any]]] = {}
    by_src: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_fmt.setdefault(r["gold_answer_format"], []).append(r)
        for src in r["gold_evidence_sources"] or []:
            by_src.setdefault(src.split(" (")[0], []).append(r)
    prior = [r for r in records if r.get("e03_qwen35_9b_allpages")]
    return {
        "questions_scored": len(records),
        "questions_total": total,
        "accuracy": acc(records),
        "accuracy_answerable": acc(ans),
        "accuracy_unanswerable": acc(unans),
        "false_abstentions": len(said_na),
        "single_page": acc([r for r in ans if len(r["gold_evidence_pages_1idx"]) == 1]),
        "multi_page": acc([r for r in ans if len(r["gold_evidence_pages_1idx"]) > 1]),
        "by_answer_format": {k: (len(v), acc(v)) for k, v in sorted(by_fmt.items())},
        "by_evidence_source": {k: (len(v), acc(v)) for k, v in sorted(by_src.items())},
        "e03_9b_allpages_think_same_questions": acc(
            [{"score": r["e03_qwen35_9b_allpages"]["think"]} for r in prior]
        ),
        "truncated": sum(bool(r.get("truncated")) for r in records),
        "calls": sum(r.get("n_calls", 0) for r in records),
        "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in records),
        "completion_tokens": sum(r.get("completion_tokens", 0) for r in records),
        "cost_usd": round(sum(r.get("cost_usd", 0.0) for r in records), 4),
        "seconds_total": round(sum(r.get("seconds", 0.0) for r in records), 1),
    }


def make_chat(
    api_url: str, api_key: str, model: str, backend: str, timeout: float = 900.0
) -> ChatFn:
    """OpenAI-compatible chat. ``backend`` decides how thinking is switched:
    ``local`` (llama.cpp / vLLM / mlx-vlm) uses ``chat_template_kwargs``,
    ``ollama`` uses ``reasoning_effort`` ("none" is the only switch its /v1 honours),
    ``openrouter`` uses OpenRouter's ``reasoning`` field and reports cost."""
    from openai import OpenAI

    client = OpenAI(
        base_url=api_url, api_key=api_key or "EMPTY", timeout=timeout, max_retries=3
    )

    def chat(
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float,
        thinking: bool,
    ) -> dict[str, Any]:
        if backend == "openrouter":
            extra: dict[str, Any] = {
                "reasoning": {"enabled": thinking},
                "usage": {"include": True},
            }
        elif backend == "ollama":
            extra = {"reasoning_effort": "medium" if thinking else "none"}
        else:
            extra = {"chat_template_kwargs": {"enable_thinking": thinking}}
        resp = client.chat.completions.create(
            model=model,
            messages=messages,  # type: ignore[arg-type]
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=extra,
        )
        msg = resp.choices[0].message
        usage = resp.usage
        return {
            "content": msg.content or "",
            "reasoning": getattr(msg, "reasoning_content", None)
            or getattr(msg, "reasoning", None)
            or "",
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "completion_tokens": usage.completion_tokens if usage else 0,
            "finish_reason": resp.choices[0].finish_reason or "",
            "cost": getattr(usage, "cost", None) if usage else None,
        }

    return chat
