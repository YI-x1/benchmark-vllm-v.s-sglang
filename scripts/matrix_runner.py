#!/usr/bin/env python3
"""Config-driven Matrix Runner for week1-week4 benchmark tasks.

The runner is intentionally dependency-light. It expands task JSON matrices,
optionally starts/stops OpenAI-compatible servers, runs the configured client,
captures logs/GPU telemetry, and writes raw artifacts that can be normalized by
``scripts/normalize_results.py``.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import platform
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = REPO_ROOT / "results"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def slug(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip())
    return value.strip("-") or "case"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def run_command(cmd: list[str], timeout_s: float = 20) -> str:
    try:
        return subprocess.check_output(
            cmd, cwd=REPO_ROOT, text=True, stderr=subprocess.STDOUT, timeout=timeout_s
        ).strip()
    except Exception as exc:
        return f"unavailable: {exc}"


def env_snapshot() -> dict[str, Any]:
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "executable": sys.executable,
        "nvidia_smi": run_command(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,driver_version",
                "--format=csv,noheader",
            ]
        ),
    }


def no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def url_root(base_url: str) -> str:
    return base_url[:-3] if base_url.rstrip("/").endswith("/v1") else base_url.rstrip("/")


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = (REPO_ROOT / path).resolve() if not Path(path).is_absolute() else Path(path)
    return read_json(config_path)


def merge_dicts(*items: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for item in items:
        for key, value in (item or {}).items():
            if key == "env" and isinstance(value, dict):
                base = dict(merged.get("env") or {})
                base.update(value)
                merged[key] = base
            else:
                merged[key] = value
    return merged


def render_text(value: Any, ctx: dict[str, Any]) -> str:
    text = str(value)
    try:
        return text.format(**ctx)
    except KeyError as exc:
        raise KeyError(f"missing template key {exc} while rendering {text!r}") from exc


def render_command(parts: list[Any], ctx: dict[str, Any]) -> list[str]:
    rendered: list[str] = []
    for part in parts:
        text = render_text(part, ctx).strip()
        if not text:
            continue
        rendered.extend(shlex.split(text))
    return rendered


@dataclass
class Case:
    case_id: str
    context: dict[str, Any]
    server: dict[str, Any]
    client: dict[str, Any]


@dataclass
class RunningServer:
    proc: subprocess.Popen[str] | None
    command: list[str]
    env: dict[str, str]
    stdout_path: Path
    stderr_path: Path
    started_at: str


class GpuSampler:
    def __init__(self, gpu_ids: list[int], interval_s: float, output_path: Path) -> None:
        self.gpu_ids = gpu_ids
        self.interval_s = interval_s
        self.output_path = output_path
        self.rows: list[dict[str, Any]] = []
        self._started = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _query(self) -> None:
        if not self.gpu_ids:
            return
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        try:
            output = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
        except Exception:
            return
        wanted = {str(gpu_id) for gpu_id in self.gpu_ids}
        offset = round(time.perf_counter() - self._started, 3)
        sampled_at = utc_now()
        for line in output.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 3 or parts[0] not in wanted:
                continue
            self.rows.append(
                {
                    "sampled_at": sampled_at,
                    "offset_s": offset,
                    "gpu_id": int(parts[0]),
                    "memory_used_mb": int(float(parts[1])),
                    "utilization_pct": float(parts[2]),
                }
            )

    def start(self) -> None:
        self._started = time.perf_counter()
        self._query()

        def loop() -> None:
            while not self._stop.wait(self.interval_s):
                self._query()

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._query()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "sampled_at",
                    "offset_s",
                    "gpu_id",
                    "memory_used_mb",
                    "utilization_pct",
                ],
            )
            writer.writeheader()
            writer.writerows(self.rows)


def build_context(task: dict[str, Any], model: dict[str, Any], server: dict[str, Any], matrix: dict[str, Any]) -> dict[str, Any]:
    ctx = merge_dicts(model, server.get("defaults", {}), server, matrix)
    ctx.pop("command", None)
    ctx.pop("env", None)
    ctx["task"] = task["task"]
    ctx["served_model_name"] = ctx.get("served_model_name") or ctx.get("model") or ctx.get("id")
    ctx["model_path"] = ctx.get("model_path") or ctx.get("local_path")
    ctx["tokenizer_path"] = ctx.get("tokenizer_path") or ctx.get("model_path")
    ctx["host"] = ctx.get("host", "0.0.0.0")
    ctx["port"] = str(ctx.get("port", 8000))
    ctx["base_url"] = ctx.get("base_url", f"http://127.0.0.1:{ctx['port']}/v1")
    ctx["server_root_url"] = url_root(ctx["base_url"])
    ctx["max_model_len"] = str(ctx.get("max_model_len", model.get("max_model_len", 32768)))
    ctx["gpu_memory_utilization"] = str(ctx.get("gpu_memory_utilization", "0.80"))
    ctx["mem_fraction_static"] = str(ctx.get("mem_fraction_static", "0.70"))
    ctx["prefix_caching_flag"] = ctx.get("prefix_caching_flag", "")
    ctx["chunked_prefill_flag"] = ctx.get("chunked_prefill_flag", "")
    tp = str(ctx.get("tensor_parallel_size", "")).strip()
    ctx["tensor_parallel_args"] = "" if not tp else f"--tensor-parallel-size {tp}"
    tool_parser = str(ctx.get("tool_parser", "")).strip()
    ctx["tool_call_args"] = "" if not tool_parser else f"--enable-auto-tool-choice --tool-call-parser {tool_parser}"
    reasoning_parser = str(ctx.get("reasoning_parser", "")).strip()
    ctx["reasoning_args"] = "" if not reasoning_parser else f"--reasoning-parser {reasoning_parser}"
    ctx["structured_outputs_args"] = ctx.get("structured_outputs_args", "")
    prompt_len = int(ctx.get("prompt_len", 0) or 0)
    shared_prefix_len = int(ctx.get("shared_prefix_len", 0) or 0)
    random_input_len = int(ctx.get("random_input_len", prompt_len - shared_prefix_len) or 0)
    if prompt_len > 0 and random_input_len < 1:
        raise ValueError(
            "random_input_len must be positive; ensure prompt_len is greater "
            f"than shared_prefix_len (prompt_len={prompt_len}, "
            f"shared_prefix_len={shared_prefix_len})"
        )
    ctx["concurrency"] = str(ctx.get("concurrency", 0))
    ctx["prompt_len"] = str(prompt_len)
    ctx["gen_len"] = str(ctx.get("gen_len", ctx.get("max_tokens", 0)))
    ctx["shared_prefix_len"] = str(shared_prefix_len)
    ctx["random_input_len"] = str(random_input_len)
    return ctx


def expand_cases(task: dict[str, Any]) -> list[Case]:
    model = load_config(task["model_config"])
    client_conf = load_config(task["client"]["config"])
    if "section" in task["client"]:
        client_conf = client_conf[task["client"]["section"]]

    cases: list[Case] = []
    for server_item in task.get("servers", []):
        server_conf = load_config(server_item["config"])
        server = merge_dicts(server_conf, server_item.get("overrides", {}))
        matrix = task.get("matrix", {})
        matrix_cases: list[dict[str, Any]]
        if "cases" in matrix:
            matrix_cases = [dict(item) for item in matrix["cases"]]
        else:
            keys = ["concurrency", "prompt_lens", "gen_lens"]
            values = [
                matrix.get("concurrency", [0]),
                matrix.get("prompt_lens", [0]),
                matrix.get("gen_lens", [0]),
            ]
            shared = matrix.get("shared_prefix_lens", [None])
            scenarios = matrix.get("prompt_scenarios", ["default"])
            matrix_cases = []
            for concurrency, prompt_len, gen_len, shared_prefix_len, scenario in itertools.product(
                values[0], values[1], values[2], shared, scenarios
            ):
                item = {
                    "concurrency": concurrency,
                    "prompt_len": prompt_len,
                    "gen_len": gen_len,
                    "prompt_scenario": scenario,
                }
                if shared_prefix_len is not None:
                    item["shared_prefix_len"] = shared_prefix_len
                matrix_cases.append(item)

        for matrix_case in matrix_cases:
            ctx = build_context(task, model, server, matrix_case)
            ctx.update(task.get("defaults", {}))
            ctx.update(matrix_case)
            ctx["server_id"] = server_item["id"]
            repeat_batches = task.get("run", {}).get("repeat_batches")
            if repeat_batches is not None:
                ctx["repeat_batches"] = repeat_batches
                ctx["benchmark_requests"] = int(ctx.get("concurrency", 0)) * int(repeat_batches)
            else:
                ctx["benchmark_requests"] = task.get("run", {}).get("benchmark_requests", ctx.get("benchmark_requests", 1))
            ctx["warmup_requests"] = task.get("run", {}).get("warmup_requests", ctx.get("warmup_requests", 0))
            ctx["server_ready_timeout_s"] = task.get("run", {}).get("server_ready_timeout_s", 900)
            case_bits = [
                task["task"],
                server_item["id"],
                f"c{ctx.get('concurrency', 0)}",
                f"p{ctx.get('prompt_len', 0)}",
                f"g{ctx.get('gen_len', ctx.get('max_tokens', 0))}",
                str(ctx.get("prompt_scenario", "")),
            ]
            if ctx.get("tool_choice_mode"):
                case_bits.append(str(ctx["tool_choice_mode"]))
            if ctx.get("thinking_token_budget") not in (None, ""):
                case_bits.append(f"think{ctx['thinking_token_budget']}")
            shared_prefix_len = str(ctx.get("shared_prefix_len", "")).strip()
            if shared_prefix_len and shared_prefix_len != "0":
                case_bits.append(f"shared{shared_prefix_len}")
            ctx["case_id"] = slug("__".join(case_bits))
            cases.append(Case(ctx["case_id"], ctx, server, client_conf))
    return cases


def wait_ready(base_url: str, timeout_s: float, proc: subprocess.Popen[str] | None) -> None:
    opener = no_proxy_opener()
    deadline = time.time() + timeout_s
    url = f"{base_url.rstrip('/')}/models"
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited before ready with code {proc.returncode}")
        try:
            with opener.open(url, timeout=5) as resp:
                if 200 <= resp.status < 300:
                    return
        except Exception:
            time.sleep(2)
    raise RuntimeError(f"server not ready after {timeout_s}s: {url}")


def stop_process(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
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


def server_env(case: Case) -> dict[str, str]:
    env = os.environ.copy()
    env.update({str(k): str(v) for k, v in case.server.get("env", {}).items()})
    env.update({str(k): str(v) for k, v in case.context.get("env", {}).items()})
    env.setdefault("NO_PROXY", "127.0.0.1,localhost")
    env.setdefault("no_proxy", "127.0.0.1,localhost")
    return env


def start_server(case: Case, run_id: str, log_root: Path, task: dict[str, Any]) -> RunningServer:
    ctx = dict(case.context)
    server_id = str(ctx.get("server_id", ctx.get("engine", "server")))
    server_log_dir = log_root / run_id / "_servers" / slug(server_id)
    server_log_dir.mkdir(parents=True, exist_ok=True)
    server_stdout = server_log_dir / "server.stdout.log"
    server_stderr = server_log_dir / "server.stderr.log"
    server_cmd = render_command(case.server["command"], ctx)
    env = server_env(case)
    started_at = utc_now()
    proc: subprocess.Popen[str] | None = None
    if not case.server.get("managed_by_client"):
        with server_stdout.open("w", encoding="utf-8") as out, server_stderr.open("w", encoding="utf-8") as err:
            proc = subprocess.Popen(
                server_cmd,
                cwd=REPO_ROOT,
                env=env,
                stdout=out,
                stderr=err,
                text=True,
                start_new_session=True,
            )
        wait_ready(str(ctx["base_url"]), float(task.get("run", {}).get("server_ready_timeout_s", 900)), proc)
    return RunningServer(proc, server_cmd, env, server_stdout, server_stderr, started_at)


def execute_case(
    case: Case,
    run_id: str,
    raw_root: Path,
    log_root: Path,
    task: dict[str, Any],
    running_server: RunningServer | None = None,
) -> dict[str, Any]:
    attempt_dir = raw_root / run_id / case.case_id / "attempt_00"
    log_dir = log_root / run_id / case.case_id / "attempt_00"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    ctx = dict(case.context)
    ctx["raw_dir"] = str(attempt_dir)
    ctx["log_dir"] = str(log_dir)
    server_cmd = render_command(case.server["command"], ctx)
    client_cmd = render_command(case.client["command"], ctx)
    env = server_env(case)
    gpu_ids = [int(item) for item in case.server.get("gpu_ids", [])]
    sampler = GpuSampler(gpu_ids, float(task.get("run", {}).get("gpu_sample_interval_s", 0.5)), attempt_dir / "gpu.csv")
    proc: subprocess.Popen[str] | None = None
    server_lifecycle = "per_server" if running_server is not None else "per_case"
    status = "success"
    failure_reason = ""
    started_at = utc_now()
    server_stdout = running_server.stdout_path if running_server else log_dir / "server.stdout.log"
    server_stderr = running_server.stderr_path if running_server else log_dir / "server.stderr.log"
    client_stdout = log_dir / "client.stdout.log"
    client_stderr = log_dir / "client.stderr.log"
    try:
        sampler.start()
        if running_server is None and not case.server.get("managed_by_client"):
            with server_stdout.open("w", encoding="utf-8") as out, server_stderr.open("w", encoding="utf-8") as err:
                proc = subprocess.Popen(
                    server_cmd,
                    cwd=REPO_ROOT,
                    env=env,
                    stdout=out,
                    stderr=err,
                    text=True,
                    start_new_session=True,
                )
            wait_ready(str(ctx["base_url"]), float(task.get("run", {}).get("server_ready_timeout_s", 900)), proc)
        elif running_server is not None and running_server.proc is not None and running_server.proc.poll() is not None:
            raise RuntimeError(f"server exited before case with code {running_server.proc.returncode}")
        with client_stdout.open("w", encoding="utf-8") as out, client_stderr.open("w", encoding="utf-8") as err:
            result = subprocess.run(
                client_cmd,
                cwd=REPO_ROOT,
                env=env,
                stdout=out,
                stderr=err,
                text=True,
                timeout=float(task.get("run", {}).get("client_timeout_s", 3600)),
                check=False,
            )
        if result.returncode != 0:
            status = "failed"
            failure_reason = f"client exited with code {result.returncode}"
    except Exception as exc:
        status = "failed"
        failure_reason = repr(exc)
    finally:
        sampler.stop()
        if running_server is None and task.get("run", {}).get("stop_server_after_case", True):
            stop_process(proc)
    meta = {
        "run_id": run_id,
        "case_id": case.case_id,
        "task": task["task"],
        "status": status,
        "failure_reason": failure_reason,
        "started_at": started_at,
        "ended_at": utc_now(),
        "context": ctx,
        "server_lifecycle": server_lifecycle,
        "server_started_at": running_server.started_at if running_server else started_at,
        "server_command": server_cmd,
        "client_command": client_cmd,
        "raw_dir": str(attempt_dir),
        "log_dir": str(log_dir),
        "client_json_path": str(attempt_dir / "client.json"),
        "gpu_metrics_path": str(attempt_dir / "gpu.csv"),
        "server_stdout_path": str(server_stdout),
        "server_stderr_path": str(server_stderr),
        "client_stdout_path": str(client_stdout),
        "client_stderr_path": str(client_stderr),
    }
    write_json(attempt_dir / "case_meta.json", meta)
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_config", help="Path to configs/tasks/*.json")
    parser.add_argument("--dry-run", action="store_true", help="Only expand cases and write manifest")
    parser.add_argument("--execute", action="store_true", help="Run the expanded cases")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--case-filter", default=None)
    args = parser.parse_args()

    task_path = Path(args.task_config)
    if not task_path.is_absolute():
        task_path = REPO_ROOT / task_path
    task = read_json(task_path)
    run_id = args.run_id or f"{stamp()}_{slug(task['task'])}"
    cases = expand_cases(task)
    if args.case_filter:
        cases = [case for case in cases if args.case_filter in case.case_id]
    if args.limit is not None:
        cases = cases[: args.limit]

    results_root = REPO_ROOT / task.get("output_root", "results")
    raw_root = results_root / "raw"
    log_root = results_root / "logs"
    server_lifecycle = task.get("run", {}).get("server_lifecycle", "per_case")
    manifest = {
        "run_id": run_id,
        "task": task["task"],
        "task_config": str(task_path),
        "status": "dry_run" if not args.execute else "running",
        "server_lifecycle": server_lifecycle,
        "created_at": utc_now(),
        "total_cases": len(cases),
        "case_ids": [case.case_id for case in cases],
        "raw_root": str(raw_root / run_id),
        "log_root": str(log_root / run_id),
        "hardware_info": env_snapshot(),
        "git_commit": run_command(["git", "rev-parse", "HEAD"], timeout_s=5),
    }
    write_json(raw_root / run_id / "run_manifest.json", manifest)

    print(f"RUN {run_id} task={task['task']} cases={len(cases)}")
    if not args.execute or args.dry_run:
        for case in cases:
            print(case.case_id)
        return 0

    completed = 0
    failed = 0
    if server_lifecycle == "per_server":
        groups: list[tuple[str, list[Case]]] = []
        for case in cases:
            server_key = str(case.context.get("server_id", case.context.get("engine", "server")))
            if not groups or groups[-1][0] != server_key:
                groups.append((server_key, [case]))
            else:
                groups[-1][1].append(case)

        case_index = 0
        for server_key, server_cases in groups:
            print(f"START server={server_key} cases={len(server_cases)}", flush=True)
            running_server: RunningServer | None = None
            try:
                running_server = start_server(server_cases[0], run_id, log_root, task)
                for case in server_cases:
                    case_index += 1
                    print(f"[{case_index}/{len(cases)}] {case.case_id}", flush=True)
                    meta = execute_case(case, run_id, raw_root, log_root, task, running_server=running_server)
                    if meta["status"] == "success":
                        completed += 1
                    else:
                        failed += 1
                        print(f"  failed: {meta['failure_reason']}", flush=True)
            except Exception as exc:
                failed += len(server_cases)
                print(f"  failed server={server_key}: {exc!r}", flush=True)
            finally:
                if running_server is not None:
                    stop_process(running_server.proc)
    else:
        for index, case in enumerate(cases, start=1):
            print(f"[{index}/{len(cases)}] {case.case_id}", flush=True)
            meta = execute_case(case, run_id, raw_root, log_root, task)
            if meta["status"] == "success":
                completed += 1
            else:
                failed += 1
                print(f"  failed: {meta['failure_reason']}", flush=True)
    manifest["status"] = "completed" if failed == 0 else "failed"
    manifest["completed_cases"] = completed
    manifest["failed_cases"] = failed
    manifest["ended_at"] = utc_now()
    write_json(raw_root / run_id / "run_manifest.json", manifest)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
