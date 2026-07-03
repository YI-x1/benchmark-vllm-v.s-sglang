#!/usr/bin/env python3
"""Evaluate OpenAI-compatible tool calling against JSONL cases."""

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


def normalize(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(value, list):
        return [normalize(item) for item in value]
    if isinstance(value, dict):
        return {str(k): normalize(v) for k, v in sorted(value.items())}
    return value


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    idx = round((len(values) - 1) * pct)
    return values[idx]


def avg_numeric(values: list[int | float | None]) -> float | None:
    numeric = [float(value) for value in values if value is not None]
    return statistics.mean(numeric) if numeric else None


def schema_matches(args: dict[str, Any] | None, schema: dict[str, Any]) -> bool:
    if args is None or not isinstance(args, dict):
        return False
    required = schema.get("required") or []
    if any(key not in args for key in required):
        return False
    properties = schema.get("properties") or {}
    if schema.get("additionalProperties") is False:
        if any(key not in properties for key in args):
            return False
    for key, prop in properties.items():
        if key not in args:
            continue
        value = args[key]
        expected_type = prop.get("type")
        if expected_type == "string" and not isinstance(value, str):
            return False
        if expected_type == "number" and not isinstance(value, (int, float)):
            return False
        if expected_type == "integer" and not isinstance(value, int):
            return False
        if expected_type == "boolean" and not isinstance(value, bool):
            return False
        if expected_type == "array" and not isinstance(value, list):
            return False
        if expected_type == "object" and not isinstance(value, dict):
            return False
        if "enum" in prop and value not in prop["enum"]:
            return False
    return True


def extract_tool_call(response: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None, bool]:
    try:
        message = response["choices"][0]["message"]
    except Exception:
        return None, None, True
    calls = message.get("tool_calls") or []
    if not calls:
        return None, None, False
    fn = calls[0].get("function") or {}
    name = fn.get("name")
    raw_args = fn.get("arguments") or "{}"
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except Exception:
        return name, None, True
    return name, args, False


def request_case(
    case: dict[str, Any],
    base_url: str,
    model: str,
    tool_choice_mode: str,
    strict_tools: bool,
    max_tokens: int,
    timeout_s: float,
) -> tuple[dict[str, Any] | None, float, str]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": case["messages"],
        "tools": case.get("tools") or [],
        "tool_choice": "auto",
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    tools = payload["tools"]
    if strict_tools:
        for tool in tools:
            if tool.get("type") == "function":
                tool.setdefault("function", {})["strict"] = True
    expected = case.get("expected_call") or {}
    if tool_choice_mode == "oracle_constrained":
        if expected.get("should_call"):
            payload["tool_choice"] = {
                "type": "function",
                "function": {"name": expected.get("tool_name")},
            }
        else:
            payload["tool_choice"] = "none"
    elif tool_choice_mode in {"none", "required"}:
        payload["tool_choice"] = tool_choice_mode
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    start = time.perf_counter()
    try:
        with opener().open(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body), (time.perf_counter() - start) * 1000.0, ""
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        return None, (time.perf_counter() - start) * 1000.0, f"HTTP {exc.code}: {body}"
    except Exception as exc:
        return None, (time.perf_counter() - start) * 1000.0, repr(exc)


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    cases = load_jsonl(Path(args.cases), args.limit)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    elapsed: list[float] = []
    for case in cases:
        response, elapsed_ms, error = request_case(
            case,
            args.base_url,
            args.model,
            args.tool_choice_mode,
            args.strict_tools,
            args.max_tokens,
            args.timeout_s,
        )
        elapsed.append(elapsed_ms)
        expected = case.get("expected_call") or {}
        expected_args = expected.get("arguments")
        expected_tool = expected.get("tool_name")
        should_call = bool(expected.get("should_call"))
        predicted_tool, predicted_args, parse_failure = (
            (None, None, True) if response is None else extract_tool_call(response)
        )
        did_call = predicted_tool is not None
        schema_ok = False
        if did_call and predicted_tool:
            schema = {}
            for tool in case.get("tools") or []:
                fn = tool.get("function") or {}
                if fn.get("name") == predicted_tool:
                    schema = fn.get("parameters") or {}
                    break
            schema_ok = schema_matches(predicted_args, schema)
        exact_ok = normalize(predicted_args) == normalize(expected_args) if should_call else not did_call
        semantic_ok = exact_ok
        if should_call and isinstance(expected_args, dict) and isinstance(predicted_args, dict):
            semantic_ok = all(
                normalize(predicted_args.get(key)) == normalize(value)
                for key, value in expected_args.items()
            )
        tool_name_ok = (predicted_tool == expected_tool) if should_call else not did_call
        timing_ok = did_call == should_call
        correct = timing_ok and (not should_call or (tool_name_ok and schema_ok and semantic_ok))
        usage = response.get("usage") if isinstance(response, dict) else {}
        prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        total_tokens = usage.get("total_tokens") if isinstance(usage, dict) else None
        elapsed_s = elapsed_ms / 1000.0 if elapsed_ms > 0 else None
        row = {
            "case_id": case.get("case_id"),
            "category": case.get("category"),
            "should_call": should_call,
            "predicted_tool": predicted_tool,
            "predicted_args": predicted_args,
            "tool_call_correct": correct,
            "tool_name_correct": tool_name_ok,
            "schema_match": schema_ok if should_call else not did_call,
            "argument_exact_match": exact_ok,
            "argument_semantic_match": semantic_ok,
            "call_timing_correct": timing_ok,
            "false_call": did_call and not should_call,
            "missed_call": should_call and not did_call,
            "malformed_json": did_call and predicted_args is None,
            "parse_failure": parse_failure,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "output_tokens_per_second": (
                completion_tokens / elapsed_s
                if completion_tokens is not None and elapsed_s
                else None
            ),
            "total_tokens_per_second": (
                total_tokens / elapsed_s if total_tokens is not None and elapsed_s else None
            ),
            "elapsed_ms": elapsed_ms,
            "error": error,
        }
        rows.append(row)
        case_dir = out_dir / str(case.get("case_id"))
        write_json(case_dir / "request.json", {"case": case})
        write_json(case_dir / "response.json", response or {"error": error})
        write_json(case_dir / "parsed.json", row)
    positives = [row for row in rows if row["should_call"]]
    predicted_positive = [row for row in rows if row["predicted_tool"] is not None]
    negatives = [row for row in rows if not row["should_call"]]

    def rate(key: str, items: list[dict[str, Any]]) -> float | None:
        if not items:
            return None
        return sum(1 for row in items if row.get(key)) / len(items)

    summary = {
        "case_count": len(rows),
        "tool_choice_mode": args.tool_choice_mode,
        "strict_tools": bool(args.strict_tools),
        "tool_call_accuracy": rate("tool_call_correct", rows),
        "tool_name_accuracy": rate("tool_name_correct", positives),
        "schema_match_rate": rate("schema_match", positives),
        "argument_exact_match": rate("argument_exact_match", positives),
        "argument_semantic_match": rate("argument_semantic_match", positives),
        "tool_selection_precision": (
            sum(1 for row in predicted_positive if row["should_call"]) / len(predicted_positive)
            if predicted_positive
            else None
        ),
        "tool_selection_recall": (
            sum(1 for row in positives if row["predicted_tool"] is not None) / len(positives)
            if positives
            else None
        ),
        "no_tool_accuracy": rate("tool_call_correct", negatives),
        "call_timing_accuracy": rate("call_timing_correct", rows),
        "false_call_rate": rate("false_call", negatives),
        "missed_call_rate": rate("missed_call", positives),
        "malformed_json_rate": rate("malformed_json", rows),
        "parse_failure_rate": rate("parse_failure", rows),
        "elapsed_avg_ms": statistics.mean(elapsed) if elapsed else None,
        "elapsed_p50_ms": statistics.median(elapsed) if elapsed else None,
        "elapsed_p95_ms": percentile(elapsed, 0.95),
        "elapsed_p99_ms": percentile(elapsed, 0.99),
        "prompt_tokens_avg": avg_numeric([row.get("prompt_tokens") for row in rows]),
        "completion_tokens_avg": avg_numeric([row.get("completion_tokens") for row in rows]),
        "total_tokens_avg": avg_numeric([row.get("total_tokens") for row in rows]),
        "request_throughput_rps": (
            len(rows) / (sum(elapsed) / 1000.0) if elapsed and sum(elapsed) > 0 else None
        ),
        "output_token_throughput_tps": (
            sum(row["completion_tokens"] for row in rows if row.get("completion_tokens") is not None)
            / (sum(elapsed) / 1000.0)
            if elapsed
            and sum(elapsed) > 0
            and any(row.get("completion_tokens") is not None for row in rows)
            else None
        ),
        "total_token_throughput_tps": (
            sum(row["total_tokens"] for row in rows if row.get("total_tokens") is not None)
            / (sum(elapsed) / 1000.0)
            if elapsed
            and sum(elapsed) > 0
            and any(row.get("total_tokens") is not None for row in rows)
            else None
        ),
        "success_rate": sum(1 for row in rows if not row["error"]) / len(rows) if rows else None,
    }
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(out_dir / "client.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tool-choice-mode", default="auto")
    parser.add_argument("--strict-tools", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--timeout-s", type=float, default=120)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    summary = evaluate(args)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
