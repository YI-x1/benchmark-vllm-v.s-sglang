# Qwen3.5-4B vLLM Prefix Cache Benchmark Runbook

本文只记录 vLLM prefix caching on/off 实验。目标是测量不同共享前缀长度、不同并发下的实际 prefix-cache hit rate、TTFT 收益和吞吐变化。

## 1. 实验目标

- 开启和关闭 vLLM prefix caching，使用同一组请求矩阵做对比。
- 构造共享前缀请求，模拟共享 system prompt 或多轮对话历史。
- 采集 vLLM `/metrics` 中的实际 token-level prefix cache counter。
- 输出可用于画曲线的结构化结果：hit rate、TTFT benefit、throughput lift。

## 2. 关键路径

```text
Workspace: /nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang
Runner:    /nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang/legacy/benchmarks/serving_benchmark.py
Config:    /nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang/legacy/benchmarks/configs/qwen35_vllm_prefix_cache.py
Results:   /nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang/legacy/benchmark_results/runs/<run_id>/
Model:     /nfs100/xiaoyixiao/models/Qwen3.5-4B
Endpoint:  http://127.0.0.1:8000/v1
GPU:       1
```

访问本机 vLLM endpoint 前设置：

```bash
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost
```

## 3. Case 矩阵

固定参数：

```text
prompt_len=8192
gen_len=64
warmup_batches=2
repeat_batches=5
reset_prefix_cache=true
collect_server_metrics=true
```

共享前缀长度：

```python
SHARED_PREFIX_TOKEN_SWEEP = [1024, 2048, 3072, 4096, 5120, 6144]
```

并发：

```python
batch_sizes = [1, 2, 4, 8, 16]
```

每个 mode 下 case 数：

```text
6 shared-prefix scenarios * 5 batch sizes = 30 cases
1 unique-prefix scenario * 5 batch sizes = 5 cases
Total = 35 cases
```

每个 case 内请求数：

```text
measured_requests = batch_size * repeat_batches
warmup_requests = batch_size * warmup_batches
total_requests = batch_size * (warmup_batches + repeat_batches)
```

## 4. 启动 vLLM Prefix Cache On

在独立终端启动服务：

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

`VLLM_SERVER_DEV_MODE=1` 必须设置，否则 `/reset_prefix_cache` 不会挂载，case 间 cache 不能隔离。

确认服务 ready：

```bash
curl --noproxy 127.0.0.1,localhost http://127.0.0.1:8000/v1/models
curl --noproxy 127.0.0.1,localhost -X POST http://127.0.0.1:8000/reset_prefix_cache
curl --noproxy 127.0.0.1,localhost http://127.0.0.1:8000/metrics | rg 'prefix_cache|cache_config_info'
```

`/metrics` 中应能看到：

```text
enable_prefix_caching="True"
vllm:prefix_cache_queries_total
vllm:prefix_cache_hits_total
```

## 5. 运行 Prefix Cache On Benchmark

```bash
cd /nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang

export VLLM_PREFIX_CACHE_MODE=on
export VLLM_API_KEY=EMPTY
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

python3 legacy/benchmarks/serving_benchmark.py \
  legacy/benchmarks/configs/qwen35_vllm_prefix_cache.py
```

当前有效结果：

```text
/nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang/legacy/benchmark_results/runs/20260615_045917_qwen35-vllm-prefix-cache-on
```

结果 sanity check：

```text
35/35 cases completed
failed_requests = 0
cache_reset = true
metrics_error = ""
unique-prefix hit rate = 0.0 for all batch sizes
```

## 6. 启动 vLLM Prefix Cache Off

停止 on 服务后，用同一张 GPU 和同一端口启动 off 服务：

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
  --enable-chunked-prefill
```

确认 `/metrics` 中：

```text
enable_prefix_caching="False"
```

## 7. 运行 Prefix Cache Off Benchmark

```bash
cd /nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang

export VLLM_PREFIX_CACHE_MODE=off
export VLLM_API_KEY=EMPTY
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

python3 legacy/benchmarks/serving_benchmark.py \
  legacy/benchmarks/configs/qwen35_vllm_prefix_cache.py
```

当前有效结果：

```text
/nfs100/xiaoyixiao/benchmark-vllm-v.s-sglang/legacy/benchmark_results/runs/20260615_035251_qwen35-vllm-prefix-cache-off
```

结果 sanity check：

```text
35/35 cases completed
failed_requests = 0
cache_reset = true
metrics_error = ""
prefix_cache_queries_delta = 0
prefix_cache_hits_delta = 0
prefix_cache_hit_rate = null
```

off 模式下 hit rate 为 `null` 是正常的，因为 prefix cache 没有 query 分母；画图时可作为 `0` baseline。

## 8. 结果字段

主要看 `cases.jsonl`、`summary.csv`、`summary.json`：

- `prompt_scenario_id`：例如 `shared-prefix-4096` 或 `unique-prefix`。
- `shared_prefix_tokens`：理论共享前缀 token 数，`unique-prefix` 为 `0`。
- `batch_size`：客户端并发请求数。
- `prefix_cache_queries_delta`：measured wave 期间 prefix-cache 查询 token 数。
- `prefix_cache_hits_delta`：measured wave 期间命中 token 数。
- `prefix_cache_hit_rate`：`hits / queries`，按 token 计。
- `ttft_p50_ms`：p50 time to first token。
- `req_per_s`：请求吞吐。
- `output_tok_per_s`：输出 token 吞吐。
- `metrics_error`：reset 或 metrics 采集失败诊断。

## 9. 曲线计算

hit rate 曲线：

```text
x = shared_prefix_tokens
series = batch_size
y = prefix_cache_hit_rate from prefix-cache-on run
```

TTFT 收益：

```text
ttft_benefit = (off.ttft_p50_ms - on.ttft_p50_ms) / off.ttft_p50_ms
```

吞吐收益：

```text
throughput_lift = (on.req_per_s - off.req_per_s) / off.req_per_s
```

on/off 匹配键：

```text
prompt_scenario_id + batch_size + prompt_len + max_tokens
```

## 10. 注意事项

- 不要使用被中断或废弃的 run 目录。
- 如果 `cache_reset=false` 或 `metrics_error` 非空，不建议用于最终曲线。
- `shared-prefix-1024` 在当前 Qwen3.5 + vLLM `mamba_cache_mode=align` 条件下 hit rate 为 `0` 是已观察现象。
- `shared-prefix-2048/3072/4096/5120/6144` 才是主要收益区间。
- `unique-prefix` 从开头就带 request/session id，hit rate 应为 `0`，用于验证没有跨 case cache 污染。
