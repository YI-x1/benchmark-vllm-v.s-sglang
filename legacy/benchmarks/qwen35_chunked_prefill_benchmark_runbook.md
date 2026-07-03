# Qwen3.5-4B vLLM Chunked Prefill Benchmark Runbook

本文只记录 vLLM chunked prefill on/off 实验。目标是观察长 prompt 场景下，chunked prefill 对 TTFT、E2E latency、吞吐和并发调度的影响。

## 1. 实验目标

- 对比 `--enable-chunked-prefill` 和 `--no-enable-chunked-prefill`。
- 使用 request-unique 长 prompt，降低 prefix cache 对 TTFT 的干扰。
- 覆盖不同 prompt 长度和不同并发，观察长上下文 prefill 调度差异。

## 2. 关键路径

```text
Workspace: /nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang
Runner:    /nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang/legacy/benchmarks/serving_benchmark.py
Config:    /nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang/legacy/benchmarks/configs/qwen35_vllm_chunked_prefill.py
Results:   /nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang/legacy/benchmark_results/runs/<run_id>/
Model:     /nfs100/xiaoyixiao/models/Qwen3.5-4B
Endpoint:  http://127.0.0.1:8000/v1
```

访问本机 endpoint 前设置：

```bash
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost
```

## 3. Case 矩阵

当前配置矩阵：

```python
batch_sizes = [1, 2, 4, 8]
prompt_lens = [8192, 16384, 24576]
gen_lens = [64]
scenario = "unique-long-prefix"
repeat_batches = 3
warmup_batches = 0
```

每个 mode 下 case 数：

```text
4 batch sizes * 3 prompt lengths = 12 cases
```

每个 case 请求数：

```text
total_requests = batch_size * repeat_batches
```

## 4. 启动 Chunked Prefill On 服务

```bash
cd /nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang
source /nfs100/xiaoyixiao/.venvs/vllm/bin/activate

export CUDA_VISIBLE_DEVICES=1
export VLLM_SERVER_DEV_MODE=1
export HF_HOME=/nfs100/xiaoyixiao/.cache/huggingface
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

vllm serve /nfs100/xiaoyixiao/models/Qwen3.5-4B \
  --served-model-name Qwen/Qwen3.5-4B \
  --host 0.0.0.0 \
  --port 8000 \
  --trust-remote-code \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.80 \
  --enable-prefix-caching \
  --enable-chunked-prefill
```

注意：这个 on 条件保留 prefix caching，是因为 Qwen3.5 在 vLLM 中开启 prefix caching 后会使用 `mamba_cache_mode=align`，该模式要求 chunked prefill 开启。

## 5. 运行 Chunked Prefill On Benchmark

```bash
cd /nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang

export VLLM_CHUNKED_PREFILL_MODE=on
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

python3 legacy/benchmarks/serving_benchmark.py \
  legacy/benchmarks/configs/qwen35_vllm_chunked_prefill.py
```

历史结果目录：

```text
/nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang/legacy/benchmark_results/runs/20260610_033835_qwen35-vllm-chunked-prefill-on
```

历史结果条件：

```text
12/12 cases completed
scenario = unique-long-prefix
batch_sizes = [1,2,4,8]
prompt_lens = [8192,16384,24576]
gen_len = 64
repeat_batches = 3
warmup_batches = 0
```

## 6. 启动 Chunked Prefill Off 服务

```bash
cd /nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang
source /nfs100/xiaoyixiao/.venvs/vllm/bin/activate

export CUDA_VISIBLE_DEVICES=1
export VLLM_SERVER_DEV_MODE=1
export HF_HOME=/nfs100/xiaoyixiao/.cache/huggingface
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

vllm serve /nfs100/xiaoyixiao/models/Qwen3.5-4B \
  --served-model-name Qwen/Qwen3.5-4B \
  --host 0.0.0.0 \
  --port 8000 \
  --trust-remote-code \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.80 \
  --no-enable-prefix-caching \
  --no-enable-chunked-prefill
```

必须同时关闭 prefix caching。否则 Qwen3.5 的 `mamba_cache_mode=align` 会要求 chunked prefill，服务启动阶段会校验失败。

## 7. 运行 Chunked Prefill Off Benchmark

```bash
cd /nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang

export VLLM_CHUNKED_PREFILL_MODE=off
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

python3 legacy/benchmarks/serving_benchmark.py \
  legacy/benchmarks/configs/qwen35_vllm_chunked_prefill.py
```

历史结果目录：

```text
/nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang/legacy/benchmark_results/runs/20260610_041305_qwen35-vllm-chunked-prefill-off
```

历史结果条件：

```text
12/12 cases completed
scenario = unique-long-prefix
batch_sizes = [1,2,4,8]
prompt_lens = [8192,16384,24576]
gen_len = 64
repeat_batches = 3
warmup_batches = 0
```

## 8. 结果字段

主要看 `cases.jsonl`、`summary.csv`、`summary.json`：

- `prompt_scenario_id`：本实验应为 `unique-long-prefix`。
- `batch_size`：客户端并发。
- `prompt_len`：长 prompt token 数。
- `ttft_p50_ms` / `ttft_p90_ms`：首 token 延迟。
- `e2e_p50_ms` / `e2e_p90_ms`：端到端延迟。
- `req_per_s`：请求吞吐。
- `output_tok_per_s`：输出 token 吞吐。
- `gpu_mem_peak_mib`：case 执行期间 GPU 显存峰值。
- `failed_requests` / `errors`：请求失败情况。

chunked prefill 实验不依赖 prefix cache hit rate；`collect_server_metrics=False` 时 prefix-cache counter 字段可以忽略。

## 9. 曲线计算

TTFT 收益：

```text
ttft_benefit = (off.ttft_p50_ms - on.ttft_p50_ms) / off.ttft_p50_ms
```

E2E 收益：

```text
e2e_benefit = (off.e2e_p50_ms - on.e2e_p50_ms) / off.e2e_p50_ms
```

吞吐收益：

```text
throughput_lift = (on.req_per_s - off.req_per_s) / off.req_per_s
```

on/off 匹配键：

```text
batch_size + prompt_len + max_tokens + prompt_scenario_id
```

## 10. 历史结果 Caveats

之前的 chunked-prefill 矩阵本身合理，但历史结果不是严格同一环境下的最终 benchmark：

- on/off Python 环境不完全一致。
- 历史 metadata 里 GPU 是 `gpu7`，而近期 prefix-cache 实验统一到了 `gpu1`。
- 历史 run 中 `/reset_prefix_cache` 返回过 404，因为当时服务没有用 `VLLM_SERVER_DEV_MODE=1` 启动。
- on 条件是 `prefix caching on + chunked prefill on`。
- off 条件是 `prefix caching off + chunked prefill off`。

如果只做趋势说明，历史结果可以使用；如果要写成严格同口径 benchmark，建议按本文命令重新跑。
