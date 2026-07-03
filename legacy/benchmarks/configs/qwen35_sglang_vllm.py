"""Qwen3.5-4B benchmark config for SGLang and vLLM.

This config follows the OpenCompass-style Python config pattern: experiment
parameters are regular Python objects, and the runner persists a resolved JSON
copy into each output run directory for reproducibility.
"""

from pathlib import Path


WORKSPACE = "/nfs100/xiaoyixiao"
LEGACY_ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "qwen3.5-4b"
SERVED_MODEL_NAME = "Qwen/Qwen3.5-4B"
MODEL_PATH = f"{WORKSPACE}/models/Qwen3.5-4B"

run = dict(
    name="qwen35-sglang-vllm-cudagraph-on",
    output_dir=str(LEGACY_ROOT / "benchmark_results" / "runs"),
    repeat_batches=5,
    timeout_s=300,
    mem_interval_s=0.2,
    disable_thinking=True,
    temperature=0,
    health_check=True,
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
        id="sglang-gpu1",
        type="openai_chat",
        engine="sglang",
        base_url="http://127.0.0.1:30000/v1",
        gpu_ids=[1],
        metadata=dict(
            cuda_graph=True,
            launch_hint=(
                "python -m sglang.launch_server "
                "--model-path /nfs100/xiaoyixiao/models/Qwen3.5-4B "
                "--served-model-name Qwen/Qwen3.5-4B "
                "--host 0.0.0.0 --port 30000 --trust-remote-code "
                "--context-length 32768 --mem-fraction-static 0.70 "
                "--reasoning-parser qwen3 --skip-server-warmup"
            ),
        ),
    ),
    dict(
        id="vllm-gpu7",
        type="openai_chat",
        engine="vllm",
        base_url="http://127.0.0.1:8000/v1",
        gpu_ids=[7],
        metadata=dict(
            cuda_graph=True,
            launch_hint=(
                "vllm serve /nfs100/xiaoyixiao/models/Qwen3.5-4B "
                "--served-model-name Qwen/Qwen3.5-4B "
                "--host 0.0.0.0 --port 8000 --trust-remote-code "
                "--max-model-len 32768 --gpu-memory-utilization 0.80"
            ),
        ),
    ),
]

matrix = dict(
    batch_sizes=[1, 2, 4, 8, 16],
    prompt_lens=[128, 512, 2048, 8192],
    gen_lens=[64, 256, 512],
)

prompt = dict(
    prefix="请阅读下面的材料，然后用中文简洁回答最后的问题。\n\n材料：",
    unit=(
        "人工智能系统需要在吞吐量、延迟、稳定性和显存占用之间取得平衡。"
        "在线推理服务通常会通过批处理、KV cache、流式输出和调度策略提升效率。"
    ),
    question="\n\n问题：请用一句话概括材料的核心观点。",
)
