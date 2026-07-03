"""Qwen3.5-4B vLLM chunked prefill benchmark config.

Run this config twice after restarting vLLM with
``VLLM_CHUNKED_PREFILL_MODE=on`` and ``VLLM_CHUNKED_PREFILL_MODE=off``. The
workload uses long, request-unique prompts to make prefill latency visible
without relying on prefix-cache reuse.
"""

import os
from pathlib import Path


WORKSPACE = "/nfs100/xiaoyixiao"
LEGACY_ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "qwen3.5-4b"
SERVED_MODEL_NAME = "Qwen/Qwen3.5-4B"
MODEL_PATH = f"{WORKSPACE}/models/Qwen3.5-4B"

CHUNKED_PREFILL_MODE = os.environ.get("VLLM_CHUNKED_PREFILL_MODE", "on").lower()
if CHUNKED_PREFILL_MODE not in {"on", "off"}:
    raise ValueError("VLLM_CHUNKED_PREFILL_MODE must be 'on' or 'off'")

CHUNKED_PREFILL_FLAG = (
    "--enable-chunked-prefill"
    if CHUNKED_PREFILL_MODE == "on"
    else "--no-enable-chunked-prefill"
)
PREFIX_CACHING_FLAG = (
    "--enable-prefix-caching"
    if CHUNKED_PREFILL_MODE == "on"
    else "--no-enable-prefix-caching"
)

run = dict(
    name=f"qwen35-vllm-chunked-prefill-{CHUNKED_PREFILL_MODE}",
    output_dir=str(LEGACY_ROOT / "benchmark_results" / "runs"),
    repeat_batches=3,
    warmup_batches=0,
    timeout_s=600,
    mem_interval_s=0.2,
    disable_thinking=True,
    temperature=0,
    health_check=True,
    reset_prefix_cache=True,
    collect_server_metrics=False,
)

models = [
    dict(
        id=MODEL_ID,
        served_name=SERVED_MODEL_NAME,
        local_path=MODEL_PATH,
        tokenizer_path=MODEL_PATH,
        metadata=dict(
            family="qwen",
            size="4b",
            source="modelscope/huggingface",
        ),
    ),
]

engines = [
    dict(
        id=f"vllm-chunked-prefill-{CHUNKED_PREFILL_MODE}-gpu7",
        type="openai_chat",
        engine="vllm",
        base_url="http://127.0.0.1:8000/v1",
        gpu_ids=[7],
        metadata=dict(
            experiment="chunked_prefill",
            chunked_prefill_mode=CHUNKED_PREFILL_MODE,
            launch_hint=(
                "vllm serve /nfs100/xiaoyixiao/models/Qwen3.5-4B "
                "--served-model-name Qwen/Qwen3.5-4B "
                "--host 0.0.0.0 --port 8000 --trust-remote-code "
                "--max-model-len 32768 --gpu-memory-utilization 0.80 "
                f"{PREFIX_CACHING_FLAG} {CHUNKED_PREFILL_FLAG}"
            ),
            vllm_flags=dict(
                enable_prefix_caching=CHUNKED_PREFILL_MODE == "on",
                enable_chunked_prefill=CHUNKED_PREFILL_MODE == "on",
            ),
        ),
    ),
]

matrix = dict(
    batch_sizes=[1, 2, 4, 8],
    prompt_lens=[8192, 16384, 24576],
    gen_lens=[64],
)

prompt = dict(
    prefix="请阅读下面的长上下文材料，然后用中文简洁回答最后的问题。\n\n材料：",
    unit=(
        "长 prompt 的 prefill 阶段会占用大量注意力计算和 KV cache 写入资源。"
        "当多个长上下文请求并发到达时，调度器需要在首 token 延迟、吞吐、"
        "显存占用和请求公平性之间做权衡。"
    ),
    question="\n\n问题：请用一句话总结长 prompt 对在线推理延迟的影响。",
    scenarios=[
        dict(
            id="unique-long-prefix",
            mode="unique_prefix",
            metadata=dict(description="long prompts with request-specific prefixes"),
        ),
    ],
)
