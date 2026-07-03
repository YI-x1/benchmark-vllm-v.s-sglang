"""Qwen3.5-4B vLLM prefix caching benchmark config.

Run this config twice with the same endpoint after restarting vLLM with
``VLLM_PREFIX_CACHE_MODE=on`` and ``VLLM_PREFIX_CACHE_MODE=off``. The Python
config records the intended mode in the run name and engine metadata.

This matrix is designed for measured hit-rate and benefit curves. It avoids
short prompt lengths where a requested shared prefix such as 1024/2048/4096
tokens would be truncated by a 512-token prompt cap.
"""

import os
from pathlib import Path


WORKSPACE = "/nfs100/xiaoyixiao"
LEGACY_ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "qwen3.5-4b"
SERVED_MODEL_NAME = "Qwen/Qwen3.5-4B"
MODEL_PATH = f"{WORKSPACE}/models/Qwen3.5-4B"

PREFIX_CACHE_MODE = os.environ.get("VLLM_PREFIX_CACHE_MODE", "on").lower()
if PREFIX_CACHE_MODE not in {"on", "off"}:
    raise ValueError("VLLM_PREFIX_CACHE_MODE must be 'on' or 'off'")

PREFIX_CACHE_FLAG = (
    "--enable-prefix-caching"
    if PREFIX_CACHE_MODE == "on"
    else "--no-enable-prefix-caching"
)
VLLM_API_KEY = os.environ.get("VLLM_API_KEY", "EMPTY")

run = dict(
    name=f"qwen35-vllm-prefix-cache-{PREFIX_CACHE_MODE}",
    output_dir=str(LEGACY_ROOT / "benchmark_results" / "runs"),
    repeat_batches=5,
    warmup_batches=2,
    timeout_s=300,
    mem_interval_s=0.2,
    disable_thinking=True,
    temperature=0,
    health_check=True,
    reset_prefix_cache=True,
    collect_server_metrics=True,
    request_headers={"Authorization": f"Bearer {VLLM_API_KEY}"},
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
        id=f"vllm-prefix-cache-{PREFIX_CACHE_MODE}-gpu1",
        type="openai_chat",
        engine="vllm",
        base_url="http://127.0.0.1:8000/v1",
        gpu_ids=[1],
        metadata=dict(
            experiment="prefix_caching",
            prefix_cache_mode=PREFIX_CACHE_MODE,
            launch_hint=(
                "vllm serve /nfs100/xiaoyixiao/models/Qwen3.5-4B "
                "--served-model-name Qwen/Qwen3.5-4B "
                "--host 0.0.0.0 --port 8000 --trust-remote-code "
                "--max-model-len 32768 --gpu-memory-utilization 0.80 "
                f"{PREFIX_CACHE_FLAG} --enable-chunked-prefill"
            ),
            launch_env=dict(
                VLLM_SERVER_DEV_MODE="1",
                VLLM_PREFIX_CACHE_MODE=PREFIX_CACHE_MODE,
            ),
            vllm_flags=dict(
                enable_prefix_caching=PREFIX_CACHE_MODE == "on",
                enable_chunked_prefill=True,
            ),
        ),
    ),
]

matrix = dict(
    batch_sizes=[1, 2, 4, 8, 16],
    prompt_lens=[8192],
    gen_lens=[64],
)

SHARED_PREFIX_TOKEN_SWEEP = [1024, 2048, 3072, 4096, 5120, 6144]

prompt = dict(
    prefix="请阅读下面的共享系统提示和材料，然后用中文简洁回答最后的问题。\n\n共享材料：",
    unit=(
        "在线推理服务通常会通过批处理、KV cache、prefix caching、"
        "chunked prefill 和流式输出调度来改善吞吐与首 token 延迟。"
    ),
    question="\n\n问题：请用一句话概括本轮请求关注的性能现象。",
    scenarios=[
        *[
            dict(
                id=f"shared-prefix-{tokens}",
                mode="shared_prefix",
                shared_prefix_tokens=tokens,
                metadata=dict(
                    description=f"shared prefix with about {tokens} tokens",
                    requested_shared_prefix_tokens=tokens,
                ),
            )
            for tokens in SHARED_PREFIX_TOKEN_SWEEP
        ],
        dict(
            id="unique-prefix",
            mode="unique_prefix",
            metadata=dict(description="control group with request-specific prefix"),
        ),
    ],
)
