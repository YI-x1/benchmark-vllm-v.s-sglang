#!/usr/bin/env python3
"""Normalize Matrix Runner raw artifacts into CSV/JSONL summaries."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]

SUMMARY_COLUMNS = [
    "run_id",
    "case_id",
    "task",
    "engine",
    "model",
    "case_count",
    "concurrency",
    "prompt_len",
    "gen_len",
    "shared_prefix_len",
    "chunked_prefill",
    "tool_choice_mode",
    "strict_tools",
    "thinking_token_budget",
    "tool_call_accuracy",
    "tool_name_accuracy",
    "schema_match_rate",
    "argument_exact_match",
    "argument_semantic_match",
    "tool_selection_precision",
    "tool_selection_recall",
    "no_tool_accuracy",
    "call_timing_accuracy",
    "false_call_rate",
    "missed_call_rate",
    "malformed_json_rate",
    "parse_failure_rate",
    "policy_success_rate",
    "parse_success_rate",
    "malformed_think_tag_rate",
    "missing_think_open_rate",
    "missing_think_close_rate",
    "interleaved_answer_before_think_close_rate",
    "parser_state_error_rate",
    "length_finish_rate",
    "unexpected_think_rate",
    "first_token_avg_ms",
    "first_think_token_avg_ms",
    "think_end_avg_ms",
    "final_answer_start_avg_ms",
    "total_latency_avg_ms",
    "elapsed_avg_ms",
    "elapsed_p50_ms",
    "elapsed_p95_ms",
    "elapsed_p99_ms",
    "prompt_tokens_avg",
    "completion_tokens_avg",
    "total_tokens_avg",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "ttft_p99_ms",
    "itl_p50_ms",
    "itl_p95_ms",
    "itl_p99_ms",
    "e2e_latency_p50_ms",
    "e2e_latency_p95_ms",
    "e2e_latency_p99_ms",
    "request_throughput_rps",
    "output_token_throughput_tps",
    "total_token_throughput_tps",
    "success_rate",
    "gpu_memory_peak_mb",
    "gpu_utilization_avg_pct",
    "gpu_utilization_p95_pct",
    "server_command",
    "client_command",
    "timestamp",
    "git_commit",
    "hardware_info",
    "status",
    "failure_reason",
    "raw_result_path",
    "log_dir",
    "gpu_metrics_path",
]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    idx = round((len(values) - 1) * pct)
    return values[idx]


def gpu_summary(path: Path) -> tuple[float | None, float | None, float | None]:
    if not path.exists():
        return None, None, None
    memories: list[float] = []
    utils: list[float] = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                memories.append(float(row["memory_used_mb"]))
                utils.append(float(row["utilization_pct"]))
            except Exception:
                pass
    return (
        max(memories) if memories else None,
        statistics.mean(utils) if utils else None,
        percentile(utils, 0.95),
    )


def load_client_metrics(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = read_json(path)
    except Exception:
        return {}
    if isinstance(data, dict) and isinstance(data.get("summary"), dict):
        merged = dict(data["summary"])
        merged.update({key: value for key, value in data.items() if key != "summary"})
        return merged
    return data if isinstance(data, dict) else {}


def normalize_case(meta_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    meta = read_json(meta_path)
    ctx = meta.get("context") or {}
    client = load_client_metrics(Path(meta.get("client_json_path", "")))
    peak_mem, util_avg, util_p95 = gpu_summary(Path(meta.get("gpu_metrics_path", "")))
    row = {key: None for key in SUMMARY_COLUMNS}
    row.update(
        {
            "run_id": meta.get("run_id"),
            "case_id": meta.get("case_id"),
            "task": meta.get("task"),
            "engine": ctx.get("engine") or ctx.get("id"),
            "model": ctx.get("served_model_name") or ctx.get("model") or ctx.get("id"),
            "concurrency": ctx.get("concurrency", 0),
            "prompt_len": ctx.get("prompt_len", 0),
            "gen_len": ctx.get("gen_len", ctx.get("max_tokens", 0)),
            "shared_prefix_len": ctx.get("shared_prefix_len"),
            "chunked_prefill": ctx.get("chunked_prefill_flag"),
            "tool_choice_mode": ctx.get("tool_choice_mode"),
            "strict_tools": ctx.get("strict_tools_flag") or ctx.get("strict_tools"),
            "thinking_token_budget": ctx.get("thinking_token_budget"),
            "server_command": " ".join(meta.get("server_command") or []),
            "client_command": " ".join(meta.get("client_command") or []),
            "timestamp": meta.get("started_at"),
            "git_commit": manifest.get("git_commit"),
            "hardware_info": json.dumps(manifest.get("hardware_info", {}), ensure_ascii=False),
            "status": meta.get("status"),
            "failure_reason": meta.get("failure_reason"),
            "raw_result_path": meta.get("client_json_path"),
            "log_dir": meta.get("log_dir"),
            "gpu_metrics_path": meta.get("gpu_metrics_path"),
            "gpu_memory_peak_mb": peak_mem,
            "gpu_utilization_avg_pct": util_avg,
            "gpu_utilization_p95_pct": util_p95,
        }
    )
    for key in SUMMARY_COLUMNS:
        if row.get(key) is None and key in client:
            row[key] = client[key]
    aliases = {
        "request_throughput_rps": ["request_throughput", "requests_per_second", "req_per_s"],
        "output_token_throughput_tps": ["output_token_throughput", "output_tok_per_s"],
        "total_token_throughput_tps": ["total_token_throughput", "total_tok_per_s"],
        "ttft_p50_ms": ["median_ttft_ms", "ttft_median_ms"],
        "ttft_p95_ms": ["p95_ttft_ms", "ttft_p95"],
        "itl_p50_ms": ["median_itl_ms", "tpot_p50_ms"],
        "e2e_latency_p50_ms": ["median_latency_ms", "e2e_p50_ms"],
    }
    for target, sources in aliases.items():
        if row.get(target) is not None:
            continue
        for source in sources:
            if source in client:
                row[target] = client[source]
                break
    return row


def normalize(raw_run: Path) -> tuple[Path, Path]:
    manifest_path = raw_run / "run_manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    rows = [
        normalize_case(path, manifest)
        for path in sorted(raw_run.glob("*/attempt_*/case_meta.json"))
    ]
    if not rows:
        raise RuntimeError(f"no case_meta.json found under {raw_run}")
    summary_dir = REPO_ROOT / "results" / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    run_id = manifest.get("run_id") or raw_run.name
    jsonl_path = summary_dir / f"{run_id}.jsonl"
    csv_path = summary_dir / f"{run_id}.csv"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return jsonl_path, csv_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_run", help="Path to results/raw/<run_id>")
    args = parser.parse_args()
    raw_run = Path(args.raw_run)
    if not raw_run.is_absolute():
        raw_run = REPO_ROOT / raw_run
    jsonl_path, csv_path = normalize(raw_run)
    print(jsonl_path)
    print(csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
