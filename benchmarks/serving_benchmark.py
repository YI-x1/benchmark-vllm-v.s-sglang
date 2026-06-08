#!/usr/bin/env python3
"""Config-driven benchmark runner for OpenAI-compatible serving engines.

The runner executes a matrix of models, engine endpoints, batch sizes, prompt
lengths, and generation lengths. It writes structured artifacts that can be
loaded into a database later without losing request-level or GPU-sample detail.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def local_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def slugify(value: str) -> str:
    value = value.lower()
    value = re.sub(r"[^a-z0-9_.-]+", "-", value)
    return value.strip("-") or "benchmark"


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def read_optional_str(config: dict[str, Any], key: str, default: str) -> str:
    value = config.get(key, default)
    if not isinstance(value, str):
        raise TypeError(f"{key} must be a string")
    return value


def read_int_list(config: dict[str, Any], key: str) -> list[int]:
    values = config.get(key)
    if not isinstance(values, list) or not values:
        raise TypeError(f"{key} must be a non-empty list")
    parsed = [int(item) for item in values]
    if any(item <= 0 for item in parsed):
        raise ValueError(f"{key} values must be positive")
    return parsed


@dataclass(frozen=True)
class ModelConfig:
    id: str
    served_name: str
    local_path: str | None = None
    tokenizer_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EngineConfig:
    id: str
    engine: str
    base_url: str
    type: str = "openai_chat"
    gpu_ids: tuple[int, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MatrixConfig:
    batch_sizes: tuple[int, ...]
    prompt_lens: tuple[int, ...]
    gen_lens: tuple[int, ...]


@dataclass(frozen=True)
class RunSettings:
    name: str
    output_dir: Path
    repeat_batches: int = 3
    timeout_s: float = 300.0
    mem_interval_s: float = 0.2
    disable_thinking: bool = True
    temperature: float = 0.0
    health_check: bool = True
    request_headers: dict[str, str] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PromptSettings:
    prefix: str
    unit: str
    question: str


@dataclass
class BenchmarkConfig:
    run: RunSettings
    models: list[ModelConfig]
    engines: list[EngineConfig]
    matrix: MatrixConfig
    prompt: PromptSettings
    raw: dict[str, Any]


@dataclass
class RequestRecord:
    run_id: str
    case_id: str
    request_id: str
    model_id: str
    engine_id: str
    ok: bool
    error: str
    ttft_s: float | None
    tpot_s: float | None
    e2e_s: float
    prompt_tokens: int
    output_tokens: int
    started_at: str
    ended_at: str


@dataclass
class GpuSample:
    run_id: str
    case_id: str
    gpu_id: int
    offset_s: float
    memory_used_mib: int
    sampled_at: str


@dataclass
class CaseSummary:
    run_id: str
    case_id: str
    model_id: str
    model_name: str
    engine_id: str
    engine: str
    engine_type: str
    base_url: str
    gpu_ids: str
    batch_size: int
    prompt_len: int
    max_tokens: int
    repeat_batches: int
    total_requests: int
    ok_requests: int
    failed_requests: int
    wall_time_s: float
    req_per_s: float
    output_tok_per_s: float
    total_tok_per_s: float
    ttft_avg_ms: float | None
    ttft_p50_ms: float | None
    ttft_p90_ms: float | None
    ttft_p99_ms: float | None
    tpot_avg_ms: float | None
    tpot_p50_ms: float | None
    tpot_p90_ms: float | None
    tpot_p99_ms: float | None
    e2e_avg_ms: float | None
    e2e_p50_ms: float | None
    e2e_p90_ms: float | None
    e2e_p99_ms: float | None
    prompt_tokens_total: int
    output_tokens_total: int
    gpu_mem_start_mib: dict[str, int]
    gpu_mem_peak_mib: dict[str, int]
    gpu_mem_end_mib: dict[str, int]
    gpu_mem_peak_delta_mib: dict[str, int]
    errors: str


class TokenCounter:
    def __init__(self, tokenizer_path: str | None) -> None:
        self.tokenizer = None
        if tokenizer_path:
            try:
                from transformers import AutoTokenizer

                self.tokenizer = AutoTokenizer.from_pretrained(
                    tokenizer_path, trust_remote_code=True
                )
            except Exception as exc:  # pragma: no cover - best effort fallback
                print(
                    f"[warn] failed to load tokenizer from {tokenizer_path}: {exc}; "
                    "falling back to whitespace/char estimate",
                    file=sys.stderr,
                )

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        return max(1, len(text) // 2)

    def make_prompt(self, target_tokens: int, prompt: PromptSettings) -> str:
        text = prompt.prefix + prompt.unit + prompt.question
        while self.count(text) < target_tokens:
            text = prompt.prefix + (prompt.unit * 2) + text[len(prompt.prefix) :]
        if self.tokenizer is None:
            return text
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        token_ids = token_ids[:target_tokens]
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)


class GpuMemorySampler:
    def __init__(self, run_id: str, case_id: str, gpu_ids: tuple[int, ...], interval_s: float) -> None:
        self.run_id = run_id
        self.case_id = case_id
        self.gpu_ids = gpu_ids
        self.interval_s = interval_s
        self.samples: list[GpuSample] = []
        self._started = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _query_one(self, gpu_id: int) -> int | None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={gpu_id}",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            return int(out.strip().splitlines()[0])
        except Exception:
            return None

    def _sample(self) -> None:
        offset_s = time.perf_counter() - self._started
        sampled_at = utc_now_iso()
        for gpu_id in self.gpu_ids:
            value = self._query_one(gpu_id)
            if value is not None:
                self.samples.append(
                    GpuSample(
                        run_id=self.run_id,
                        case_id=self.case_id,
                        gpu_id=gpu_id,
                        offset_s=offset_s,
                        memory_used_mib=value,
                        sampled_at=sampled_at,
                    )
                )

    def start(self) -> None:
        if not self.gpu_ids:
            return
        self._started = time.perf_counter()
        self._sample()

        def loop() -> None:
            while not self._stop.wait(self.interval_s):
                self._sample()

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self.gpu_ids:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._sample()

    def summary(self) -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, int]]:
        by_gpu: dict[int, list[int]] = {}
        for sample in self.samples:
            by_gpu.setdefault(sample.gpu_id, []).append(sample.memory_used_mib)
        start = {str(gpu_id): values[0] for gpu_id, values in by_gpu.items() if values}
        peak = {str(gpu_id): max(values) for gpu_id, values in by_gpu.items() if values}
        end = {str(gpu_id): values[-1] for gpu_id, values in by_gpu.items() if values}
        delta = {
            gpu_id: max(0, peak[gpu_id] - start[gpu_id])
            for gpu_id in peak
            if gpu_id in start
        }
        return start, peak, end, delta


def load_python_config(path: Path) -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location("serving_benchmark_config", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load config from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {
        key: getattr(module, key)
        for key in ("run", "models", "engines", "matrix", "prompt")
        if hasattr(module, key)
    }


def parse_config(raw: dict[str, Any]) -> BenchmarkConfig:
    run_raw = dict(raw.get("run") or {})
    matrix_raw = dict(raw.get("matrix") or {})
    prompt_raw = dict(raw.get("prompt") or {})
    models_raw = raw.get("models")
    engines_raw = raw.get("engines")
    if not isinstance(models_raw, list) or not models_raw:
        raise TypeError("config must define non-empty models list")
    if not isinstance(engines_raw, list) or not engines_raw:
        raise TypeError("config must define non-empty engines list")

    run = RunSettings(
        name=read_optional_str(run_raw, "name", "serving-benchmark"),
        output_dir=Path(read_optional_str(run_raw, "output_dir", "benchmark_results/runs")),
        repeat_batches=int(run_raw.get("repeat_batches", 3)),
        timeout_s=float(run_raw.get("timeout_s", 300)),
        mem_interval_s=float(run_raw.get("mem_interval_s", 0.2)),
        disable_thinking=bool(run_raw.get("disable_thinking", True)),
        temperature=float(run_raw.get("temperature", 0)),
        health_check=bool(run_raw.get("health_check", True)),
        request_headers=dict(run_raw.get("request_headers") or {}),
        extra_body=dict(run_raw.get("extra_body") or {}),
    )
    if run.repeat_batches <= 0:
        raise ValueError("run.repeat_batches must be positive")

    models = [
        ModelConfig(
            id=read_optional_str(item, "id", ""),
            served_name=read_optional_str(item, "served_name", ""),
            local_path=item.get("local_path"),
            tokenizer_path=item.get("tokenizer_path") or item.get("local_path"),
            metadata=dict(item.get("metadata") or {}),
        )
        for item in models_raw
    ]
    engines = [
        EngineConfig(
            id=read_optional_str(item, "id", ""),
            engine=read_optional_str(item, "engine", ""),
            base_url=read_optional_str(item, "base_url", "").rstrip("/"),
            type=read_optional_str(item, "type", "openai_chat"),
            gpu_ids=tuple(int(gpu_id) for gpu_id in (item.get("gpu_ids") or [])),
            metadata=dict(item.get("metadata") or {}),
        )
        for item in engines_raw
    ]
    for model in models:
        if not model.id or not model.served_name:
            raise ValueError("each model must define id and served_name")
    for engine in engines:
        if not engine.id or not engine.engine or not engine.base_url:
            raise ValueError("each engine must define id, engine, and base_url")
        if engine.type != "openai_chat":
            raise ValueError(f"unsupported engine type {engine.type!r}; only openai_chat is supported")

    matrix = MatrixConfig(
        batch_sizes=tuple(read_int_list(matrix_raw, "batch_sizes")),
        prompt_lens=tuple(read_int_list(matrix_raw, "prompt_lens")),
        gen_lens=tuple(read_int_list(matrix_raw, "gen_lens")),
    )
    prompt = PromptSettings(
        prefix=read_optional_str(
            prompt_raw,
            "prefix",
            "请阅读下面的材料，然后用中文简洁回答最后的问题。\n\n材料：",
        ),
        unit=read_optional_str(
            prompt_raw,
            "unit",
            "人工智能系统需要在吞吐量、延迟、稳定性和显存占用之间取得平衡。"
            "在线推理服务通常会通过批处理、KV cache、流式输出和调度策略提升效率。",
        ),
        question=read_optional_str(
            prompt_raw,
            "question",
            "\n\n问题：请用一句话概括材料的核心观点。",
        ),
    )
    return BenchmarkConfig(
        run=run,
        models=models,
        engines=engines,
        matrix=matrix,
        prompt=prompt,
        raw=raw,
    )


def resolved_config(config: BenchmarkConfig) -> dict[str, Any]:
    return json_safe(
        {
            "run": asdict(config.run),
            "models": [asdict(item) for item in config.models],
            "engines": [asdict(item) for item in config.engines],
            "matrix": asdict(config.matrix),
            "prompt": asdict(config.prompt),
        }
    )


def no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def check_models(engine: EngineConfig, timeout_s: float) -> None:
    opener = no_proxy_opener()
    with opener.open(f"{engine.base_url}/models", timeout=timeout_s) as resp:
        if resp.status != 200:
            raise RuntimeError(f"{engine.id} /models returned {resp.status}")


def stream_chat_completion(
    run_id: str,
    case_id: str,
    request_id: str,
    model: ModelConfig,
    engine: EngineConfig,
    prompt: str,
    max_tokens: int,
    prompt_tokens: int,
    token_counter: TokenCounter,
    run: RunSettings,
) -> RequestRecord:
    payload: dict[str, Any] = {
        "model": model.served_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": run.temperature,
        "stream": True,
    }
    if run.disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    payload.update(run.extra_body)

    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer EMPTY",
    }
    headers.update(run.request_headers)

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{engine.base_url}/chat/completions",
        data=data,
        headers=headers,
        method="POST",
    )
    opener = no_proxy_opener()
    started_at = utc_now_iso()
    start = time.perf_counter()
    first_token_at: float | None = None
    output_parts: list[str] = []
    error = ""
    try:
        with opener.open(req, timeout=run.timeout_s) as resp:
            while True:
                line = resp.readline()
                if not line:
                    break
                line = line.strip()
                if not line or not line.startswith(b"data:"):
                    continue
                raw = line[len(b"data:") :].strip()
                if raw == b"[DONE]":
                    break
                event = json.loads(raw.decode("utf-8"))
                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                    or ""
                )
                if piece:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    output_parts.append(piece)
        end = time.perf_counter()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        end = time.perf_counter()
        error = f"HTTP {exc.code}: {body}"
    except Exception as exc:
        end = time.perf_counter()
        error = repr(exc)

    output_text = "".join(output_parts)
    output_tokens = token_counter.count(output_text) if output_text else 0
    e2e_s = end - start
    ttft_s = None if first_token_at is None else first_token_at - start
    if ttft_s is None or output_tokens <= 1:
        tpot_s = None
    else:
        tpot_s = max(0.0, (e2e_s - ttft_s) / (output_tokens - 1))
    ok = first_token_at is not None and not error
    if not ok and not error:
        error = "no streamed token received"
    return RequestRecord(
        run_id=run_id,
        case_id=case_id,
        request_id=request_id,
        model_id=model.id,
        engine_id=engine.id,
        ok=ok,
        error="" if ok else error,
        ttft_s=ttft_s,
        tpot_s=tpot_s,
        e2e_s=e2e_s,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        started_at=started_at,
        ended_at=utc_now_iso(),
    )


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    idx = round((len(sorted_values) - 1) * pct)
    return sorted_values[idx]


def ms(value: float | None) -> float | None:
    return None if value is None else value * 1000.0


def summarize_latency(values: list[float]) -> tuple[float | None, ...]:
    if not values:
        return (None, None, None, None)
    return (
        ms(statistics.mean(values)),
        ms(percentile(values, 0.50)),
        ms(percentile(values, 0.90)),
        ms(percentile(values, 0.99)),
    )


def make_case_id(
    model: ModelConfig,
    engine: EngineConfig,
    batch_size: int,
    prompt_len: int,
    gen_len: int,
) -> str:
    return "__".join(
        [
            slugify(model.id),
            slugify(engine.id),
            f"bs{batch_size}",
            f"prompt{prompt_len}",
            f"gen{gen_len}",
        ]
    )


def run_case(
    run_id: str,
    model: ModelConfig,
    engine: EngineConfig,
    batch_size: int,
    prompt_len: int,
    gen_len: int,
    repeat_batches: int,
    prompt: str,
    prompt_tokens: int,
    token_counter: TokenCounter,
    run: RunSettings,
) -> tuple[CaseSummary, list[RequestRecord], list[GpuSample]]:
    case_id = make_case_id(model, engine, batch_size, prompt_len, gen_len)
    total_requests = batch_size * repeat_batches
    sampler = GpuMemorySampler(run_id, case_id, engine.gpu_ids, run.mem_interval_s)
    sampler.start()
    started = time.perf_counter()
    records: list[RequestRecord] = []

    with ThreadPoolExecutor(max_workers=batch_size) as executor:
        futures = [
            executor.submit(
                stream_chat_completion,
                run_id,
                case_id,
                f"{case_id}__req{request_index:05d}",
                model,
                engine,
                prompt,
                gen_len,
                prompt_tokens,
                token_counter,
                run,
            )
            for request_index in range(total_requests)
        ]
        for future in as_completed(futures):
            records.append(future.result())

    wall_time = time.perf_counter() - started
    sampler.stop()
    mem_start, mem_peak, mem_end, mem_delta = sampler.summary()

    ok = [item for item in records if item.ok]
    errors = [item.error for item in records if not item.ok]
    ttfts = [item.ttft_s for item in ok if item.ttft_s is not None]
    tpots = [item.tpot_s for item in ok if item.tpot_s is not None]
    e2es = [item.e2e_s for item in ok]
    prompt_total = sum(item.prompt_tokens for item in ok)
    output_total = sum(item.output_tokens for item in ok)
    ttft_avg, ttft_p50, ttft_p90, ttft_p99 = summarize_latency(ttfts)
    tpot_avg, tpot_p50, tpot_p90, tpot_p99 = summarize_latency(tpots)
    e2e_avg, e2e_p50, e2e_p90, e2e_p99 = summarize_latency(e2es)

    summary = CaseSummary(
        run_id=run_id,
        case_id=case_id,
        model_id=model.id,
        model_name=model.served_name,
        engine_id=engine.id,
        engine=engine.engine,
        engine_type=engine.type,
        base_url=engine.base_url,
        gpu_ids=",".join(str(item) for item in engine.gpu_ids),
        batch_size=batch_size,
        prompt_len=prompt_len,
        max_tokens=gen_len,
        repeat_batches=repeat_batches,
        total_requests=total_requests,
        ok_requests=len(ok),
        failed_requests=len(errors),
        wall_time_s=wall_time,
        req_per_s=(len(ok) / wall_time) if wall_time > 0 else 0.0,
        output_tok_per_s=(output_total / wall_time) if wall_time > 0 else 0.0,
        total_tok_per_s=((prompt_total + output_total) / wall_time)
        if wall_time > 0
        else 0.0,
        ttft_avg_ms=ttft_avg,
        ttft_p50_ms=ttft_p50,
        ttft_p90_ms=ttft_p90,
        ttft_p99_ms=ttft_p99,
        tpot_avg_ms=tpot_avg,
        tpot_p50_ms=tpot_p50,
        tpot_p90_ms=tpot_p90,
        tpot_p99_ms=tpot_p99,
        e2e_avg_ms=e2e_avg,
        e2e_p50_ms=e2e_p50,
        e2e_p90_ms=e2e_p90,
        e2e_p99_ms=e2e_p99,
        prompt_tokens_total=prompt_total,
        output_tokens_total=output_total,
        gpu_mem_start_mib=mem_start,
        gpu_mem_peak_mib=mem_peak,
        gpu_mem_end_mib=mem_end,
        gpu_mem_peak_delta_mib=mem_delta,
        errors=" | ".join(errors[:3]),
    )
    return summary, records, sampler.samples


def run_command(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(
            cmd,
            text=True,
            stderr=subprocess.STDOUT,
            timeout=10,
        ).strip()
    except Exception as exc:
        return f"unavailable: {exc}"


def collect_environment_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "captured_at": utc_now_iso(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "executable": sys.executable,
        "nvidia_smi": run_command(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"]),
    }
    try:
        import torch

        snapshot["torch"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count(),
            "cuda_version": torch.version.cuda,
        }
    except Exception as exc:
        snapshot["torch"] = f"unavailable: {exc}"
    return snapshot


class OutputWriter:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.cases_jsonl = (run_dir / "cases.jsonl").open("w", encoding="utf-8")
        self.requests_jsonl = (run_dir / "requests.jsonl").open("w", encoding="utf-8")
        self.gpu_samples_jsonl = (run_dir / "gpu_samples.jsonl").open("w", encoding="utf-8")

    def write_case(
        self,
        summary: CaseSummary,
        requests: list[RequestRecord],
        gpu_samples: list[GpuSample],
    ) -> None:
        self.cases_jsonl.write(json.dumps(json_safe(asdict(summary)), ensure_ascii=False) + "\n")
        self.cases_jsonl.flush()
        for item in requests:
            self.requests_jsonl.write(json.dumps(json_safe(asdict(item)), ensure_ascii=False) + "\n")
        self.requests_jsonl.flush()
        for item in gpu_samples:
            self.gpu_samples_jsonl.write(json.dumps(json_safe(asdict(item)), ensure_ascii=False) + "\n")
        self.gpu_samples_jsonl.flush()

    def close(self) -> None:
        self.cases_jsonl.close()
        self.requests_jsonl.close()
        self.gpu_samples_jsonl.close()


def write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(value), f, ensure_ascii=False, indent=2)


def write_summary_files(run_dir: Path, cases: list[CaseSummary]) -> None:
    rows = [json_safe(asdict(item)) for item in cases]
    write_json(run_dir / "summary.json", rows)
    if not rows:
        return
    csv_rows: list[dict[str, Any]] = []
    for row in rows:
        csv_rows.append(
            {
                key: json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else value
                for key, value in row.items()
            }
        )
    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)


def prepare_run_dir(config: BenchmarkConfig, config_path: Path, run_id: str) -> Path:
    run_dir = config.run.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config_path, run_dir / "config.py")
    write_json(run_dir / "resolved_config.json", resolved_config(config))
    return run_dir


def count_cases(config: BenchmarkConfig) -> int:
    return (
        len(config.models)
        * len(config.engines)
        * len(config.matrix.batch_sizes)
        * len(config.matrix.prompt_lens)
        * len(config.matrix.gen_lens)
    )


def run_benchmark(config: BenchmarkConfig, config_path: Path, dry_run: bool) -> int:
    os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
    os.environ.setdefault("no_proxy", "127.0.0.1,localhost")

    run_id = f"{local_stamp()}_{slugify(config.run.name)}"
    run_dir = prepare_run_dir(config, config_path, run_id)
    environment = collect_environment_snapshot()
    run_metadata: dict[str, Any] = {
        "run_id": run_id,
        "name": config.run.name,
        "started_at": utc_now_iso(),
        "status": "dry_run" if dry_run else "running",
        "total_cases": count_cases(config),
        "environment": environment,
    }
    write_json(run_dir / "run.json", run_metadata)

    print(f"Run ID: {run_id}")
    print(f"Run dir: {run_dir}")
    print(f"Total cases: {run_metadata['total_cases']}")
    if dry_run:
        run_metadata["ended_at"] = utc_now_iso()
        run_metadata["status"] = "dry_run"
        write_json(run_dir / "run.json", run_metadata)
        return 0

    if config.run.health_check:
        for engine in config.engines:
            check_models(engine, timeout_s=min(config.run.timeout_s, 20))

    token_counters = {
        model.id: TokenCounter(model.tokenizer_path or model.local_path)
        for model in config.models
    }
    prompts: dict[tuple[str, int], str] = {}
    prompt_token_counts: dict[tuple[str, int], int] = {}
    for model in config.models:
        token_counter = token_counters[model.id]
        for prompt_len in config.matrix.prompt_lens:
            prompt_text = token_counter.make_prompt(prompt_len, config.prompt)
            prompts[(model.id, prompt_len)] = prompt_text
            prompt_token_counts[(model.id, prompt_len)] = token_counter.count(prompt_text)

    cases: list[CaseSummary] = []
    writer = OutputWriter(run_dir)
    case_index = 0
    try:
        for model in config.models:
            token_counter = token_counters[model.id]
            for engine in config.engines:
                for batch_size in config.matrix.batch_sizes:
                    for prompt_len in config.matrix.prompt_lens:
                        for gen_len in config.matrix.gen_lens:
                            case_index += 1
                            print(
                                f"[{case_index}/{run_metadata['total_cases']}] "
                                f"model={model.id} engine={engine.id} "
                                f"bs={batch_size} prompt={prompt_len} gen={gen_len}",
                                flush=True,
                            )
                            summary, requests, gpu_samples = run_case(
                                run_id=run_id,
                                model=model,
                                engine=engine,
                                batch_size=batch_size,
                                prompt_len=prompt_len,
                                gen_len=gen_len,
                                repeat_batches=config.run.repeat_batches,
                                prompt=prompts[(model.id, prompt_len)],
                                prompt_tokens=prompt_token_counts[(model.id, prompt_len)],
                                token_counter=token_counter,
                                run=config.run,
                            )
                            writer.write_case(summary, requests, gpu_samples)
                            cases.append(summary)
                            print(
                                f"  ok={summary.ok_requests}/{summary.total_requests} "
                                f"req/s={summary.req_per_s:.3f} "
                                f"out_tok/s={summary.output_tok_per_s:.1f} "
                                f"ttft_p50_ms={summary.ttft_p50_ms} "
                                f"tpot_p50_ms={summary.tpot_p50_ms}",
                                flush=True,
                            )
    except Exception:
        run_metadata["status"] = "failed"
        run_metadata["ended_at"] = utc_now_iso()
        write_json(run_dir / "run.json", run_metadata)
        raise
    finally:
        writer.close()

    write_summary_files(run_dir, cases)
    run_metadata["status"] = "completed"
    run_metadata["ended_at"] = utc_now_iso()
    run_metadata["completed_cases"] = len(cases)
    write_json(run_dir / "run.json", run_metadata)
    print(f"Wrote structured results to {run_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path, help="Python config file path")
    parser.add_argument("--dry-run", action="store_true", help="Load config and create run metadata only")
    args = parser.parse_args()

    raw = load_python_config(args.config)
    config = parse_config(raw)
    return run_benchmark(config, args.config, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
