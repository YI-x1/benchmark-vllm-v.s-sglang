#!/usr/bin/env python3
"""Evaluate streaming reasoning / <think> parsing for OpenAI-compatible APIs."""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def stream_case(
    case: dict[str, Any],
    base_url: str,
    model: str,
    thinking_token_budget: int | None,
    timeout_s: float,
) -> tuple[list[dict[str, Any]], str]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": case["messages"],
        "stream": True,
        "max_tokens": case.get("max_tokens", 1024),
        "temperature": 0,
    }
    if thinking_token_budget is not None:
        payload["chat_template_kwargs"] = {"thinking_budget": thinking_token_budget}
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    chunks: list[dict[str, Any]] = []
    start = time.perf_counter()
    try:
        with opener().open(req, timeout=timeout_s) as resp:
            while True:
                line = resp.readline()
                if not line:
                    break
                line = line.strip()
                if not line or not line.startswith(b"data:"):
                    continue
                raw = line[len(b"data:") :].strip()
                now_ms = (time.perf_counter() - start) * 1000.0
                if raw == b"[DONE]":
                    chunks.append({"offset_ms": now_ms, "done": True})
                    break
                event = json.loads(raw.decode("utf-8"))
                choices = event.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta") or {}
                chunks.append(
                    {
                        "offset_ms": now_ms,
                        "content": delta.get("content") or "",
                        "reasoning": delta.get("reasoning")
                        or delta.get("reasoning_content")
                        or "",
                        "finish_reason": choice.get("finish_reason"),
                        "raw": event,
                    }
                )
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        return chunks, f"HTTP {exc.code}: {body}"
    except Exception as exc:
        return chunks, repr(exc)
    return chunks, ""


def parse_chunks(case: dict[str, Any], chunks: list[dict[str, Any]], error: str) -> dict[str, Any]:
    reasoning_parts: list[str] = []
    answer_parts: list[str] = []
    first_token_ms = None
    first_think_ms = None
    think_end_ms = None
    final_answer_start_ms = None
    finish_reason = None
    parser_state_error = False
    for chunk in chunks:
        offset = chunk.get("offset_ms")
        content = chunk.get("content") or ""
        reasoning = chunk.get("reasoning") or ""
        if chunk.get("finish_reason"):
            finish_reason = chunk.get("finish_reason")
        if (content or reasoning) and first_token_ms is None:
            first_token_ms = offset
        if reasoning:
            reasoning_parts.append(reasoning)
            if first_think_ms is None:
                first_think_ms = offset
            think_end_ms = offset
        if content:
            answer_parts.append(content)
            if final_answer_start_ms is None and "</think>" not in content:
                final_answer_start_ms = offset

    raw_content = "".join(answer_parts)
    raw_reasoning = "".join(reasoning_parts)
    has_structured_reasoning = bool(raw_reasoning)
    malformed_think = False
    missing_open = False
    missing_close = False
    interleaved = False
    if not has_structured_reasoning and "<think" in raw_content:
        open_idx = raw_content.find("<think")
        close_idx = raw_content.find("</think>")
        malformed_think = open_idx >= 0 and raw_content.find(">") < open_idx
        missing_open = close_idx >= 0 and open_idx < 0
        missing_close = open_idx >= 0 and close_idx < 0
        if open_idx >= 0 and close_idx >= 0:
            think_text = raw_content[raw_content.find(">", open_idx) + 1 : close_idx]
            answer_text = raw_content[close_idx + len("</think>") :]
            raw_reasoning = think_text
            raw_content = answer_text
            first_think_ms = first_think_ms if first_think_ms is not None else first_token_ms
            think_end_ms = think_end_ms if think_end_ms is not None else first_token_ms
            final_answer_start_ms = final_answer_start_ms if final_answer_start_ms is not None else think_end_ms
    expected = case.get("expected") or {}
    allows_think = expected.get("allows_think", True)
    final_required = expected.get("final_answer_required", True)
    has_answer = bool(raw_content.strip())
    has_think = bool(raw_reasoning.strip())
    unexpected_think = (not allows_think) and has_think
    policy_success = (not final_required or has_answer) and not unexpected_think and not error
    total_latency_ms = None
    for chunk in reversed(chunks):
        if chunk.get("offset_ms") is not None:
            total_latency_ms = chunk["offset_ms"]
            break
    return {
        "case_id": case.get("case_id"),
        "category": case.get("category"),
        "policy_success": policy_success,
        "parse_success": not error and not parser_state_error,
        "malformed_think_tag": malformed_think,
        "missing_think_open": missing_open,
        "missing_think_close": missing_close,
        "interleaved_answer_before_think_close": interleaved,
        "parser_state_error": parser_state_error,
        "length_finished": finish_reason == "length",
        "unexpected_think": unexpected_think,
        "first_token_ms": first_token_ms,
        "first_think_token_ms": first_think_ms,
        "think_end_ms": think_end_ms,
        "final_answer_start_ms": final_answer_start_ms,
        "total_latency_ms": total_latency_ms,
        "finish_reason": finish_reason,
        "reasoning": raw_reasoning,
        "answer": raw_content,
        "error": error,
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    cases = load_jsonl(Path(args.cases), args.limit)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parsed_rows: list[dict[str, Any]] = []
    for case in cases:
        case_dir = out_dir / str(case.get("case_id"))
        chunks, error = stream_case(
            case,
            args.base_url,
            args.model,
            args.thinking_token_budget,
            args.timeout_s,
        )
        parsed = parse_chunks(case, chunks, error)
        parsed_rows.append(parsed)
        write_json(case_dir / "request.json", {"case": case})
        with (case_dir / "stream_chunks.jsonl").open("w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        write_json(case_dir / "parsed.json", parsed)

    def rate(key: str) -> float | None:
        if not parsed_rows:
            return None
        return sum(1 for row in parsed_rows if row.get(key)) / len(parsed_rows)

    def avg(key: str) -> float | None:
        values = [row[key] for row in parsed_rows if row.get(key) is not None]
        return statistics.mean(values) if values else None

    summary = {
        "case_count": len(parsed_rows),
        "policy_success_rate": rate("policy_success"),
        "parse_success_rate": rate("parse_success"),
        "malformed_think_tag_rate": rate("malformed_think_tag"),
        "missing_think_open_rate": rate("missing_think_open"),
        "missing_think_close_rate": rate("missing_think_close"),
        "interleaved_answer_before_think_close_rate": rate("interleaved_answer_before_think_close"),
        "parser_state_error_rate": rate("parser_state_error"),
        "length_finish_rate": rate("length_finished"),
        "unexpected_think_rate": rate("unexpected_think"),
        "first_token_avg_ms": avg("first_token_ms"),
        "first_think_token_avg_ms": avg("first_think_token_ms"),
        "think_end_avg_ms": avg("think_end_ms"),
        "final_answer_start_avg_ms": avg("final_answer_start_ms"),
        "total_latency_avg_ms": avg("total_latency_ms"),
        "success_rate": sum(1 for row in parsed_rows if not row["error"]) / len(parsed_rows)
        if parsed_rows
        else None,
    }
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in parsed_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(out_dir / "client.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--thinking-token-budget", type=int, default=None)
    parser.add_argument("--timeout-s", type=float, default=180)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    summary = evaluate(args)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
