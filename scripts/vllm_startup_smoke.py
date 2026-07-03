#!/usr/bin/env python3
"""Smoke-test vLLM startup params for large local models."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


CASES: list[dict[str, Any]] = [
    {
        "id": "qwen25_14b_tp1_len16384_u095",
        "model": "qwen25_14b_instruct",
        "model_path": "/nfs100/xiaoyixiao/models/Qwen2.5-14B-Instruct",
        "served_model_name": "Qwen/Qwen2.5-14B-Instruct",
        "cuda_visible_devices": "7",
        "max_model_len": 16384,
        "gpu_memory_utilization": 0.95,
        "tool_parser": "hermes",
    },
    {
        "id": "qwen25_14b_tp1_len8192_u090",
        "model": "qwen25_14b_instruct",
        "model_path": "/nfs100/xiaoyixiao/models/Qwen2.5-14B-Instruct",
        "served_model_name": "Qwen/Qwen2.5-14B-Instruct",
        "cuda_visible_devices": "7",
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.90,
        "tool_parser": "hermes",
    },
    {
        "id": "qwq_32b_tp2_len8192_u090",
        "model": "qwq_32b",
        "model_path": "/nfs100/xiaoyixiao/models/QwQ-32B",
        "served_model_name": "Qwen/QwQ-32B",
        "cuda_visible_devices": "1,2",
        "tensor_parallel_size": 2,
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.90,
        "tool_parser": "hermes",
    },
    {
        "id": "qwq_32b_tp4_len8192_u090",
        "model": "qwq_32b",
        "model_path": "/nfs100/xiaoyixiao/models/QwQ-32B",
        "served_model_name": "Qwen/QwQ-32B",
        "cuda_visible_devices": "1,2,3,4",
        "tensor_parallel_size": 4,
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.90,
        "tool_parser": "hermes",
    },
    {
        "id": "glm45_air_fp8_tp4_len8192_u090",
        "model": "glm45_air_fp8",
        "model_path": "/nfs100/xiaoyixiao/models/GLM-4.5-Air-FP8",
        "served_model_name": "zai-org/GLM-4.5-Air-FP8",
        "cuda_visible_devices": "1,2,3,4",
        "tensor_parallel_size": 4,
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.90,
        "tool_parser": "glm45",
    },
    {
        "id": "glm45_air_fp8_tp3_len8192_u090",
        "model": "glm45_air_fp8",
        "model_path": "/nfs100/xiaoyixiao/models/GLM-4.5-Air-FP8",
        "served_model_name": "zai-org/GLM-4.5-Air-FP8",
        "cuda_visible_devices": "1,2,3",
        "tensor_parallel_size": 3,
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.9,
        "tool_parser": "glm45",
    },
    {
        "id": "glm45_air_fp8_tp3_len4096_u090",
        "model": "glm45_air_fp8",
        "model_path": "/nfs100/xiaoyixiao/models/GLM-4.5-Air-FP8",
        "served_model_name": "zai-org/GLM-4.5-Air-FP8",
        "cuda_visible_devices": "1,2,3",
        "tensor_parallel_size": 3,
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.9,
        "tool_parser": "glm45",
    },
]


def command_for_case(case: dict[str, Any]) -> list[str]:
    cmd = [
        "vllm",
        "serve",
        case["model_path"],
        "--served-model-name",
        case["served_model_name"],
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--trust-remote-code",
        "--max-model-len",
        str(case["max_model_len"]),
        "--gpu-memory-utilization",
        str(case["gpu_memory_utilization"]),
    ]
    if case.get("tensor_parallel_size"):
        cmd += ["--tensor-parallel-size", str(case["tensor_parallel_size"])]
    if case.get("tool_parser"):
        cmd += ["--enable-auto-tool-choice", "--tool-call-parser", case["tool_parser"]]
    return cmd


def endpoint_ready(timeout_s: float, proc: subprocess.Popen[str] | None) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with opener.open("http://127.0.0.1:8000/v1/models", timeout=5) as resp:
                return 200 <= resp.status < 300
        except Exception:
            time.sleep(2)
    return False


def stop_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            proc.kill()
        proc.wait(timeout=10)


def run_case(case: dict[str, Any], output_root: Path, timeout_s: float) -> dict[str, Any]:
    case_dir = output_root / case["id"]
    case_dir.mkdir(parents=True, exist_ok=True)
    cmd = command_for_case(case)
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": case["cuda_visible_devices"],
            "HF_HOME": "/nfs100/xiaoyixiao/.cache/huggingface",
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
    )
    started = time.perf_counter()
    with (case_dir / "server.stdout.log").open("w", encoding="utf-8") as stdout, (
        case_dir / "server.stderr.log"
    ).open("w", encoding="utf-8") as stderr:
        proc = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            stdout=stdout,
            stderr=stderr,
            text=True,
            start_new_session=True,
        )
    ready = endpoint_ready(timeout_s, proc)
    elapsed_s = round(time.perf_counter() - started, 3)
    row = {
        **case,
        "command": cmd,
        "started_at": utc_now_iso(),
        "ready": ready,
        "elapsed_s": elapsed_s,
        "server_pid": proc.pid,
        "returncode_before_stop": proc.poll(),
        "stdout_path": str(case_dir / "server.stdout.log"),
        "stderr_path": str(case_dir / "server.stderr.log"),
    }
    stop_process(proc)
    row["returncode_after_stop"] = proc.returncode
    (case_dir / "result.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--timeout-s", type=float, default=900)
    parser.add_argument("--case-filter", default=None)
    args = parser.parse_args()

    output_root = args.output_root or REPO_ROOT / "results" / "startup_smoke" / stamp()
    cases = CASES
    if args.case_filter:
        cases = [case for case in cases if args.case_filter in case["id"]]
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in cases:
        print(f"RUN {case['id']}", flush=True)
        row = run_case(case, output_root, args.timeout_s)
        rows.append(row)
        print(f"  ready={row['ready']} elapsed_s={row['elapsed_s']}", flush=True)
        # Stop after the first successful startup per model to save time.
        if row["ready"]:
            model = row["model"]
            cases = [c for c in cases if c["model"] != model or c["id"] == case["id"]]
    (output_root / "summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(output_root)
    return 0 if any(row["ready"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
