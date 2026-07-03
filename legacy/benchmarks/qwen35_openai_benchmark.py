#!/usr/bin/env python3
"""Benchmark Qwen3.5-4B served by OpenAI-compatible inference engines.

The script measures request throughput, token throughput, TTFT, TPOT,
end-to-end latency, and GPU memory for a matrix of concurrency ("batch size"),
prompt length, and generation length.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_MODEL_PATH = "/nfs100/xiaoyixiao/models/Qwen3.5-4B"
LEGACY_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = LEGACY_ROOT / "benchmark_results"
DEFAULT_ENGINES = [
    "sglang=http://127.0.0.1:30000/v1:1",
    "vllm=http://127.0.0.1:8000/v1:7",
]


@dataclass(frozen=True)
class Engine:
    name: str
    base_url: str
    gpu_id: int | None


@dataclass
class RequestMetric:
    ok: bool
    error: str
    ttft_s: float | None
    tpot_s: float | None
    e2e_s: float
    prompt_tokens: int
    output_tokens: int


@dataclass
class CaseResult:
    engine: str
    base_url: str
    gpu_id: int | None
    batch_size: int
    prompt_len: int
    max_tokens: int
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
    gpu_mem_start_mib: int | None
    gpu_mem_peak_mib: int | None
    gpu_mem_end_mib: int | None
    gpu_mem_peak_delta_mib: int | None
    errors: str


class TokenCounter:
    def __init__(self, model_path: str | None) -> None:
        self.tokenizer = None
        if model_path:
            try:
                from transformers import AutoTokenizer

                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_path, trust_remote_code=True
                )
            except Exception as exc:  # pragma: no cover - best effort fallback
                print(
                    f"[warn] failed to load tokenizer from {model_path}: {exc}; "
                    "falling back to whitespace/char estimate",
                    file=sys.stderr,
                )

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        # Conservative fallback for mixed Chinese/English text.
        return max(1, len(text) // 2)

    def make_prompt(self, target_tokens: int) -> str:
        prefix = (
            "请阅读下面的材料，然后用中文简洁回答最后的问题。\n\n"
            "材料："
        )
        unit = (
            "人工智能系统需要在吞吐量、延迟、稳定性和显存占用之间取得平衡。"
            "在线推理服务通常会通过批处理、KV cache、流式输出和调度策略提升效率。"
        )
        question = "\n\n问题：请用一句话概括材料的核心观点。"
        text = prefix + unit + question
        while self.count(text) < target_tokens:
            text = prefix + (unit * 2) + text[len(prefix) :]
        if self.tokenizer is None:
            return text
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        token_ids = token_ids[:target_tokens]
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)


class GpuMemorySampler:
    def __init__(self, gpu_id: int | None, interval_s: float = 0.2) -> None:
        self.gpu_id = gpu_id
        self.interval_s = interval_s
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _query(self) -> int | None:
        if self.gpu_id is None:
            return None
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_id}",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            return int(out.strip().splitlines()[0])
        except Exception:
            return None

    def start(self) -> int | None:
        first = self._query()
        if first is not None:
            self.samples.append(first)

        def loop() -> None:
            while not self._stop.wait(self.interval_s):
                sample = self._query()
                if sample is not None:
                    self.samples.append(sample)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return first

    def stop(self) -> tuple[int | None, int | None]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        last = self._query()
        if last is not None:
            self.samples.append(last)
        peak = max(self.samples) if self.samples else None
        return peak, last


def parse_engine(raw: str) -> Engine:
    try:
        name, rest = raw.split("=", 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "engine must look like name=http://host:port/v1:gpu_id"
        ) from exc

    gpu_id: int | None = None
    base_url = rest
    tail = rest.rsplit(":", 1)
    if len(tail) == 2 and tail[1].isdigit():
        base_url, gpu_raw = tail
        gpu_id = int(gpu_raw)
    return Engine(name=name, base_url=base_url.rstrip("/"), gpu_id=gpu_id)


def parse_int_list(raw: str) -> list[int]:
    values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("list must not be empty")
    return values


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


def no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def stream_chat_completion(
    engine: Engine,
    model: str,
    prompt: str,
    max_tokens: int,
    prompt_tokens: int,
    token_counter: TokenCounter,
    timeout_s: float,
    disable_thinking: bool,
) -> RequestMetric:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{engine.base_url}/chat/completions",
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer EMPTY",
        },
        method="POST",
    )

    opener = no_proxy_opener()
    start = time.perf_counter()
    first_token_at: float | None = None
    output_parts: list[str] = []
    try:
        with opener.open(req, timeout=timeout_s) as resp:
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
        return RequestMetric(
            ok=False,
            error=f"HTTP {exc.code}: {body}",
            ttft_s=None,
            tpot_s=None,
            e2e_s=time.perf_counter() - start,
            prompt_tokens=prompt_tokens,
            output_tokens=0,
        )
    except Exception as exc:
        return RequestMetric(
            ok=False,
            error=repr(exc),
            ttft_s=None,
            tpot_s=None,
            e2e_s=time.perf_counter() - start,
            prompt_tokens=prompt_tokens,
            output_tokens=0,
        )

    output_text = "".join(output_parts)
    output_tokens = token_counter.count(output_text)
    e2e_s = end - start
    ttft_s = None if first_token_at is None else first_token_at - start
    if ttft_s is None or output_tokens <= 1:
        tpot_s = None
    else:
        tpot_s = max(0.0, (e2e_s - ttft_s) / (output_tokens - 1))
    return RequestMetric(
        ok=first_token_at is not None,
        error="" if first_token_at is not None else "no streamed token received",
        ttft_s=ttft_s,
        tpot_s=tpot_s,
        e2e_s=e2e_s,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
    )


def run_case(
    engine: Engine,
    model: str,
    prompt: str,
    prompt_tokens: int,
    prompt_len: int,
    max_tokens: int,
    batch_size: int,
    repeat_batches: int,
    token_counter: TokenCounter,
    timeout_s: float,
    disable_thinking: bool,
    mem_interval_s: float,
) -> CaseResult:
    total_requests = batch_size * repeat_batches
    sampler = GpuMemorySampler(engine.gpu_id, mem_interval_s)
    mem_start = sampler.start()
    started = time.perf_counter()

    results: list[RequestMetric] = []
    with ThreadPoolExecutor(max_workers=batch_size) as executor:
        futures = [
            executor.submit(
                stream_chat_completion,
                engine,
                model,
                prompt,
                max_tokens,
                prompt_tokens,
                token_counter,
                timeout_s,
                disable_thinking,
            )
            for _ in range(total_requests)
        ]
        for future in as_completed(futures):
            results.append(future.result())

    wall_time = time.perf_counter() - started
    mem_peak, mem_end = sampler.stop()

    ok = [item for item in results if item.ok]
    errors = [item.error for item in results if not item.ok]
    ttfts = [item.ttft_s for item in ok if item.ttft_s is not None]
    tpots = [item.tpot_s for item in ok if item.tpot_s is not None]
    e2es = [item.e2e_s for item in ok]
    prompt_total = sum(item.prompt_tokens for item in ok)
    output_total = sum(item.output_tokens for item in ok)
    ttft_avg, ttft_p50, ttft_p90, ttft_p99 = summarize_latency(ttfts)
    tpot_avg, tpot_p50, tpot_p90, tpot_p99 = summarize_latency(tpots)
    e2e_avg, e2e_p50, e2e_p90, e2e_p99 = summarize_latency(e2es)
    peak_delta = (
        None
        if mem_start is None or mem_peak is None
        else max(0, mem_peak - mem_start)
    )

    return CaseResult(
        engine=engine.name,
        base_url=engine.base_url,
        gpu_id=engine.gpu_id,
        batch_size=batch_size,
        prompt_len=prompt_len,
        max_tokens=max_tokens,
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
        gpu_mem_peak_delta_mib=peak_delta,
        errors=" | ".join(errors[:3]),
    )


def check_models(engine: Engine, timeout_s: float) -> None:
    opener = no_proxy_opener()
    with opener.open(f"{engine.base_url}/models", timeout=timeout_s) as resp:
        if resp.status != 200:
            raise RuntimeError(f"{engine.name} /models returned {resp.status}")


def write_outputs(results: list[CaseResult], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"qwen35_benchmark_{stamp}.csv"
    json_path = output_dir / f"qwen35_benchmark_{stamp}.json"

    rows = [asdict(item) for item in results]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    return csv_path, json_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--engine",
        action="append",
        type=parse_engine,
        default=None,
        help=(
            "Engine spec: name=http://host:port/v1:gpu_id. "
            "Can be passed multiple times."
        ),
    )
    parser.add_argument("--batch-sizes", type=parse_int_list, default=[1, 2, 4, 8])
    parser.add_argument("--prompt-lens", type=parse_int_list, default=[128, 512, 2048])
    parser.add_argument("--gen-lens", type=parse_int_list, default=[64, 256])
    parser.add_argument("--repeat-batches", type=int, default=3)
    parser.add_argument("--timeout-s", type=float, default=300)
    parser.add_argument("--mem-interval-s", type=float, default=0.2)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--disable-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-health-check", action="store_true")
    args = parser.parse_args()
    if args.engine is None:
        args.engine = [parse_engine(item) for item in DEFAULT_ENGINES]

    # Avoid proxying localhost requests through cluster-wide HTTP proxies.
    os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
    os.environ.setdefault("no_proxy", "127.0.0.1,localhost")

    token_counter = TokenCounter(args.model_path)
    prompts = {
        prompt_len: token_counter.make_prompt(prompt_len)
        for prompt_len in args.prompt_lens
    }
    prompt_token_counts = {
        prompt_len: token_counter.count(prompt)
        for prompt_len, prompt in prompts.items()
    }

    if not args.skip_health_check:
        for engine in args.engine:
            check_models(engine, timeout_s=20)

    results: list[CaseResult] = []
    total_cases = (
        len(args.engine)
        * len(args.batch_sizes)
        * len(args.prompt_lens)
        * len(args.gen_lens)
    )
    case_idx = 0
    for engine in args.engine:
        for batch_size in args.batch_sizes:
            for prompt_len in args.prompt_lens:
                for gen_len in args.gen_lens:
                    case_idx += 1
                    print(
                        f"[{case_idx}/{total_cases}] engine={engine.name} "
                        f"bs={batch_size} prompt={prompt_len} gen={gen_len}",
                        flush=True,
                    )
                    result = run_case(
                        engine=engine,
                        model=args.model,
                        prompt=prompts[prompt_len],
                        prompt_tokens=prompt_token_counts[prompt_len],
                        prompt_len=prompt_len,
                        max_tokens=gen_len,
                        batch_size=batch_size,
                        repeat_batches=args.repeat_batches,
                        token_counter=token_counter,
                        timeout_s=args.timeout_s,
                        disable_thinking=args.disable_thinking,
                        mem_interval_s=args.mem_interval_s,
                    )
                    print(
                        f"  ok={result.ok_requests}/{result.total_requests} "
                        f"req/s={result.req_per_s:.3f} "
                        f"out_tok/s={result.output_tok_per_s:.1f} "
                        f"ttft_p50_ms={result.ttft_p50_ms} "
                        f"tpot_p50_ms={result.tpot_p50_ms} "
                        f"peak_mem={result.gpu_mem_peak_mib} MiB",
                        flush=True,
                    )
                    results.append(result)

    if not results:
        print("No results produced", file=sys.stderr)
        return 1
    csv_path, json_path = write_outputs(results, args.output_dir)
    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
