# Qwen3.5-4B Serving Benchmark Runbook

本文记录 Qwen3.5-4B 在 SGLang 和 vLLM 两个 OpenAI-compatible 推理服务上的启动、连通性 smoke test、完整矩阵 benchmark 运行方式，以及 `qwen35_openai_benchmark.py` 的设计思路。

## 1. 路径和端口约定

工作目录：

```bash
cd /nfs100/xiaoyixiao
```

关键路径：

- 模型本地目录：`/nfs100/xiaoyixiao/models/Qwen3.5-4B`
- SGLang 环境：`/nfs100/xiaoyixiao/.venvs/sglang`
- vLLM 环境：`/nfs100/xiaoyixiao/.venvs/vllm`
- benchmark / OpenCompass 环境：`/nfs100/xiaoyixiao/.venvs/opencompass`
- benchmark 脚本：`/nfs100/xiaoyixiao/benchmarks/qwen35_openai_benchmark.py`

服务约定：

- SGLang：`http://127.0.0.1:30000/v1`，GPU `1`
- vLLM：`http://127.0.0.1:8000/v1`，GPU `7`
- 对外暴露的模型名统一为：`Qwen/Qwen3.5-4B`

注意：服务器环境里存在全局 HTTP 代理变量，访问本机服务前建议设置：

```bash
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost
```

这里需要让访问本机地址时绕过已有的全局代理。否则 `curl`、Python HTTP 客户端或服务进程内部访问 `127.0.0.1:30000/8000` 时，请求可能被转发到代理服务器；代理服务器无法访问这台机器自己的 `127.0.0.1` 端口，因此本机服务明明已经启动，也可能返回 `502`。

## 2. 检查空闲 GPU

启动推理服务前先看 GPU 显存占用：

```bash
nvidia-smi
```

重点看每张卡的 `Memory-Usage`。例如：

```text
GPU 2:      0MiB / 40960MiB
GPU 3:      0MiB / 40960MiB
GPU 7:  35726MiB / 40960MiB
```

这种情况下 GPU `2` 和 `3` 是空闲卡，GPU `7` 已经被占用，不适合作为新服务的目标 GPU。

如果 `Processes` 表能列出 PID，可以继续看进程是不是自己的服务：

```bash
ps -fp <PID>
```

也可以筛选常见推理服务进程：

```bash
ps -ef | egrep 'sglang|vllm|launch_server|api_server|Qwen3.5|serving_benchmark' | grep -v grep
```

注意：有些环境下 `nvidia-smi` 上方显示显存被占用，但底部 `Processes` 表为空。这通常是容器、namespace、权限或残留 CUDA context 导致的。不要贸然杀未知进程；优先换到显存为 `0MiB` 或足够空闲的 GPU。

如果临时换 GPU，比如把 SGLang 放到 GPU `2`、vLLM 放到 GPU `3`，启动服务时需要改：

```bash
export CUDA_VISIBLE_DEVICES=2  # SGLang
export CUDA_VISIBLE_DEVICES=3  # vLLM
```

同时要同步修改结构化 benchmark 配置里的 `gpu_ids`，否则显存采样会记录到旧 GPU：

```python
# benchmarks/configs/qwen35_sglang_vllm.py

# SGLang
gpu_ids=[2]

# vLLM
gpu_ids=[3]
```

## 3. 启动 SGLang 服务

在一个独立终端中运行：

```bash
cd /nfs100/xiaoyixiao
source .venvs/sglang/bin/activate
export CUDA_VISIBLE_DEVICES=1
export HF_HOME=/nfs100/xiaoyixiao/.cache/huggingface
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

python -m sglang.launch_server \
  --model-path /nfs100/xiaoyixiao/models/Qwen3.5-4B \
  --served-model-name Qwen/Qwen3.5-4B \
  --host 0.0.0.0 \
  --port 30000 \
  --trust-remote-code \
  --context-length 32768 \
  --mem-fraction-static 0.70 \
  --reasoning-parser qwen3 \
  --skip-server-warmup \
  --disable-cuda-graph
```

这版命令是最终成功启动的版本。几个关键点：

- SGLang `0.5.9` 使用 `--context-length`，不是 vLLM 风格的 `--max-model-len`。
- 模型使用本地路径，避免两个服务同时从 Hugging Face 拉取模型导致下载慢或锁冲突。
- `--skip-server-warmup` 和 `--disable-cuda-graph` 是为了绕过当时 warmup 阶段的 502 / 进程退出问题，优先保证服务稳定可用。
- `--served-model-name Qwen/Qwen3.5-4B` 用来让 API 请求里的 `model` 字段保持一致。

## 4. 启动 vLLM 服务

在另一个独立终端中运行：

```bash
cd /nfs100/xiaoyixiao
source .venvs/vllm/bin/activate
export CUDA_VISIBLE_DEVICES=7
export HF_HOME=/nfs100/xiaoyixiao/.cache/huggingface
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

vllm serve /nfs100/xiaoyixiao/models/Qwen3.5-4B \
  --served-model-name Qwen/Qwen3.5-4B \
  --host 0.0.0.0 \
  --port 8000 \
  --trust-remote-code \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.80
```

这版命令同样使用本地模型目录，并把服务模型名设为 `Qwen/Qwen3.5-4B`，方便同一份 benchmark 脚本同时请求两个引擎。

## 5. 检查服务是否 ready

服务启动后，先在第三个终端里检查 `/v1/models`：

```bash
cd /nfs100/xiaoyixiao
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

curl http://127.0.0.1:30000/v1/models
curl http://127.0.0.1:8000/v1/models
```

如果两个接口都能返回模型列表，再进行 chat 请求或 benchmark。若返回 `502`，先确认：

- 服务是否仍在加载模型。
- `NO_PROXY/no_proxy` 是否已设置。
- GPU 显存是否被其他进程占用。
- SGLang 是否使用了 `--context-length` 而不是 `--max-model-len`。

## 6. 关闭服务

如果服务是在前台终端启动的，优先在对应终端按：

```text
Ctrl-C
```

然后确认端口已经释放：

```bash
curl http://127.0.0.1:30000/v1/models
curl http://127.0.0.1:8000/v1/models
```

如果 curl 失败或连接不上，说明对应服务已经停止。也可以用进程名确认：

```bash
ps -ef | egrep 'sglang|vllm|launch_server|api_server|Qwen3.5' | grep -v grep
```

如果服务不是前台启动，或者终端已经丢失，先找到 PID：

```bash
ps -ef | egrep 'sglang|vllm|launch_server|api_server|Qwen3.5' | grep -v grep
```

确认 PID 是自己启动的服务后，先优雅停止：

```bash
kill <PID>
```

等待几秒后检查：

```bash
nvidia-smi
ps -fp <PID>
```

如果进程仍然存在、显存没有释放，并且已经确认不是别人的任务，再强制停止：

```bash
kill -9 <PID>
```

停止后再次运行：

```bash
nvidia-smi
```

确认对应 GPU 的显存已经释放。不要杀不认识的 PID；如果 `nvidia-smi` 看见显存占用但 `Processes` 表为空，优先换空闲 GPU，而不是盲目清理系统进程。

## 7. 运行 smoke test

smoke test 只验证链路是否打通，不代表完整性能结论。它的参数是：

- engine：SGLang + vLLM
- batch size：`1`
- prompt length：`32`
- generation length：`8`
- repeat batches：`1`
- 每个 engine 只跑一个很小请求

运行命令：

```bash
cd /nfs100/xiaoyixiao
source .venvs/opencompass/bin/activate
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

python -m py_compile benchmarks/qwen35_openai_benchmark.py

python benchmarks/qwen35_openai_benchmark.py \
  --batch-sizes 1 \
  --prompt-lens 32 \
  --gen-lens 8 \
  --repeat-batches 1 \
  --timeout-s 120 \
  --output-dir benchmark_results/smoke
```

已成功跑出的 smoke test 结果：

- CSV：`/nfs100/xiaoyixiao/benchmark_results/smoke/qwen35_benchmark_20260603_041124.csv`
- JSON：`/nfs100/xiaoyixiao/benchmark_results/smoke/qwen35_benchmark_20260603_041124.json`

smoke test 的目标是确认：

- 两个 OpenAI-compatible endpoint 都能响应 `/v1/models`。
- `/v1/chat/completions` 的 streaming 响应可解析。
- TTFT、TPOT、E2E latency 能被采集。
- GPU memory sampler 能通过 `nvidia-smi` 采样。
- CSV/JSON 输出链路正常。

## 8. 运行完整矩阵 benchmark

完整矩阵覆盖：

- batch size：`1,2,4,8,16`
- prompt length：`128,512,2048,8192`
- generation length：`64,256,512`
- engine：SGLang + vLLM
- repeat batches：`5`

总 case 数：

```text
2 engines * 5 batch sizes * 4 prompt lengths * 3 generation lengths = 120 cases
```

每个 case 的请求数是：

```text
total_requests = batch_size * repeat_batches
```

运行命令：

```bash
cd /nfs100/xiaoyixiao
source .venvs/opencompass/bin/activate
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

python benchmarks/qwen35_openai_benchmark.py \
  --batch-sizes 1,2,4,8,16 \
  --prompt-lens 128,512,2048,8192 \
  --gen-lens 64,256,512 \
  --repeat-batches 5 \
  --output-dir benchmark_results/qwen35_full
```

已成功跑出的完整矩阵结果：

- CSV：`/nfs100/xiaoyixiao/benchmark_results/qwen35_full/qwen35_benchmark_20260603_070706.csv`
- JSON：`/nfs100/xiaoyixiao/benchmark_results/qwen35_full/qwen35_benchmark_20260603_070706.json`

运行过程中脚本会逐个 case 打印类似下面的进度：

```text
[1/120] engine=sglang bs=1 prompt=128 gen=64
  ok=5/5 req/s=... out_tok/s=... ttft_p50_ms=... tpot_p50_ms=... peak_mem=... MiB
```

## 9. Benchmark 脚本设计思路

脚本目标是对两个 OpenAI-compatible 推理服务做同口径对比，重点覆盖吞吐、延迟和显存三类指标。

### 7.1 Engine 抽象

脚本用 `Engine` 表示一个待测推理服务：

- `name`：引擎名，例如 `sglang` 或 `vllm`
- `base_url`：OpenAI-compatible base URL，例如 `http://127.0.0.1:30000/v1`
- `gpu_id`：该服务绑定的物理 GPU，用于 `nvidia-smi` 显存采样

默认引擎配置是：

```text
sglang=http://127.0.0.1:30000/v1:1
vllm=http://127.0.0.1:8000/v1:7
```

也可以通过多次传入 `--engine name=http://host:port/v1:gpu_id` 覆盖默认配置。

### 7.2 Prompt 构造和 token 计数

`TokenCounter` 优先从本地模型目录加载 Hugging Face tokenizer：

```text
/nfs100/xiaoyixiao/models/Qwen3.5-4B
```

它负责两件事：

- 根据目标 prompt length 构造接近指定 token 数的中文 prompt。
- 对 prompt 和输出文本做 token 计数。

如果 tokenizer 加载失败，脚本会退化到字符长度估算，保证 benchmark 仍能运行，但此时 token/s 的精确度会下降。

### 7.3 Streaming 请求和延迟指标

脚本用 `/v1/chat/completions` 的 streaming 模式发请求：

```json
{
  "model": "Qwen/Qwen3.5-4B",
  "messages": [{"role": "user", "content": "..."}],
  "max_tokens": 64,
  "temperature": 0,
  "stream": true,
  "chat_template_kwargs": {"enable_thinking": false}
}
```

选择 streaming 是因为 TTFT 必须依赖首个 token 到达时间才能测准。脚本采集：

- `TTFT`：请求发出到第一个 streamed token 到达的时间。
- `TPOT`：首 token 之后，平均每个输出 token 的间隔，计算方式近似为 `(E2E - TTFT) / (output_tokens - 1)`。
- `E2E latency`：请求发出到完整响应结束的总耗时。

同时兼容 Qwen reasoning 输出字段，解析顺序包括：

- `delta.content`
- `delta.reasoning_content`
- `delta.reasoning`

### 7.4 Batch size 的实现方式

这里的 batch size 不是直接调用引擎内部 batch API，而是通过客户端并发模拟在线服务压力：

- 每个 case 创建一个 `ThreadPoolExecutor(max_workers=batch_size)`。
- 同一 case 的总请求数是 `batch_size * repeat_batches`。
- 所有请求共享相同 prompt length 和 generation length。
- case 结束后用成功请求数和 wall time 计算吞吐。

这样更接近在线 serving 场景中的并发请求压力，也能同时覆盖调度、排队、prefill 和 decode 行为。

### 7.5 吞吐指标

每个 case 输出三种吞吐：

- `req_per_s`：成功请求数 / case wall time。
- `output_tok_per_s`：成功请求产生的输出 token 总数 / case wall time。
- `total_tok_per_s`：成功请求的 prompt token + output token 总数 / case wall time。

其中 `req/s` 更适合看请求处理能力，`output token/s` 更适合看 decode 生成速度，`total token/s` 会同时受 prompt length 和 output length 影响。

### 7.6 GPU 显存采样

`GpuMemorySampler` 在每个 case 开始时启动后台线程，按固定间隔调用：

```bash
nvidia-smi --id=<gpu_id> --query-gpu=memory.used --format=csv,noheader,nounits
```

脚本记录：

- `gpu_mem_start_mib`
- `gpu_mem_peak_mib`
- `gpu_mem_end_mib`
- `gpu_mem_peak_delta_mib`

由于两个服务启动后通常已经预分配 KV cache 或显存池，所以单个 case 的 peak delta 不一定很大；更重要的是观察不同配置下是否接近显存上限、是否出现 OOM 或显存异常增长。

### 7.7 输出格式

脚本每次运行会在 `--output-dir` 下写入两份带时间戳的文件：

- `qwen35_benchmark_<timestamp>.csv`
- `qwen35_benchmark_<timestamp>.json`

CSV 便于用表格、pandas 或绘图工具继续分析；JSON 便于程序化处理或嵌入 Canvas 可视化。

## 10. 常见问题

### 8.1 为什么 SGLang 要用 `--skip-server-warmup`

本次部署中 SGLang 在内置 warmup 阶段曾出现 502 并退出。跳过 server warmup、禁用 CUDA graph、降低 `mem-fraction-static` 后服务稳定启动。代价是可能牺牲部分极致性能，但更适合先完成稳定对比。

### 8.2 为什么要设置 `NO_PROXY`

服务器 shell 中有全局 HTTP 代理变量，例如 `HTTP_PROXY` / `HTTPS_PROXY` / `http_proxy` / `https_proxy`。如果不设置 `NO_PROXY=127.0.0.1,localhost`，Python 或 `curl` 访问本地 OpenAI-compatible endpoint 时可能走代理，而不是直接连接本机端口。

这会导致 `http://127.0.0.1:30000/v1` 或 `http://127.0.0.1:8000/v1` 被代理服务器处理。代理服务器看到的 `127.0.0.1` 是它自己，不是当前这台机器上的 SGLang/vLLM 服务，所以可能返回 `502`。

因此这里设置 `NO_PROXY/no_proxy` 的目的不是使用代理，而是让 `127.0.0.1` 和 `localhost` 这类本机请求绕过代理，直接访问本机启动的推理服务。

### 8.3 为什么完整矩阵用 benchmark 脚本而不是 OpenCompass

OpenCompass 更擅长做模型质量评测、数据集管理、评测任务编排和结果汇总；本任务重点是底层 serving 性能，包括 TTFT、TPOT、吞吐和 GPU memory。它们需要 streaming 时间戳和 GPU 采样，因此用自定义脚本更直接。

可以把 OpenCompass 作为辅助：

- 管理或复用评测 prompt / dataset。
- 对相同服务 endpoint 做质量评测。
- 把性能 benchmark 和质量评测结果并排分析，避免只看速度不看效果。

## 11. 可视化结果

当前 benchmark 结果已经整理到 Cursor Canvas：

```text
/root/.cursor/projects/nfs100-xiaoyixiao/canvases/qwen35-serving-benchmark.canvas.tsx
```

其中包含 smoke test、完整矩阵聚合图、指标定义和结果解读。

## 12. 通用结构化 benchmark runner

后续如果要评估不同推理引擎、不同模型、不同 GPU，可以使用新的配置化 runner：

```text
/nfs100/xiaoyixiao/benchmarks/serving_benchmark.py
```

当前 Qwen3.5-4B + SGLang/vLLM 的 Python 配置文件是：

```text
/nfs100/xiaoyixiao/benchmarks/configs/qwen35_sglang_vllm.py
```

先做 dry-run，验证配置能加载、case 数量正确、run 元数据能落盘：

```bash
cd /nfs100/xiaoyixiao
python3 benchmarks/serving_benchmark.py \
  benchmarks/configs/qwen35_sglang_vllm.py \
  --dry-run
```

正式运行：

```bash
cd /nfs100/xiaoyixiao
source .venvs/opencompass/bin/activate
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

python benchmarks/serving_benchmark.py \
  benchmarks/configs/qwen35_sglang_vllm.py
```

每次运行会生成一个独立目录：

```text
benchmark_results/runs/<run_id>/
```

目录内包含：

- `config.py`：本次运行使用的原始 Python 配置副本。
- `resolved_config.json`：解析后的最终配置，方便复现和入库。
- `run.json`：run 级元信息，包括 `run_id`、case 数、环境快照、GPU 信息等。
- `cases.jsonl`：case 级聚合结果，一行对应一个模型/引擎/batch/prompt/gen 组合。
- `requests.jsonl`：request 级明细，包含每个请求的 TTFT、TPOT、E2E、token 数和错误信息。
- `gpu_samples.jsonl`：case 执行期间的 GPU 显存时间序列。
- `summary.csv`：case 聚合结果的 CSV 版本，方便快速查看或导入表格工具。
- `summary.json`：case 聚合结果的 JSON 版本，方便 Canvas 或其他程序消费。

这种结构相比旧脚本的单个 CSV/JSON 更适合入库复用：`run.json` 对应一次实验，`cases.jsonl` 对应实验矩阵中的配置点，`requests.jsonl` 和 `gpu_samples.jsonl` 保留了后续做统计分析、异常诊断和可视化所需的原始明细。

## 13. vLLM Prefix Cache 与 Chunked Prefill 实验

新的结构化 runner 支持按请求生成 prompt 场景、warmup wave、vLLM prefix cache counter 差分，以及可选的 `/reset_prefix_cache`。相关配置文件是：

```text
/nfs100/xiaoyixiao/benchmarks/configs/qwen35_vllm_prefix_cache.py
/nfs100/xiaoyixiao/benchmarks/configs/qwen35_vllm_chunked_prefill.py
```

### 13.1 Prefix cache on/off

同一份配置通过 `VLLM_PREFIX_CACHE_MODE` 选择本次 run 记录为 `on` 还是 `off`。启动 vLLM 时必须使用匹配的开关。

Prefix cache 开启：

```bash
cd /nfs100/xiaoyixiao
source .venvs/vllm/bin/activate
export CUDA_VISIBLE_DEVICES=7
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

运行 benchmark：

```bash
cd /nfs100/xiaoyixiao
source .venvs/opencompass/bin/activate
export VLLM_PREFIX_CACHE_MODE=on
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

python benchmarks/serving_benchmark.py \
  benchmarks/configs/qwen35_vllm_prefix_cache.py
```

Prefix cache 关闭时，先停止上面的 vLLM 服务，再用 `--no-enable-prefix-caching` 重启，并把 benchmark 环境变量改成 `off`：

```bash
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

```bash
export VLLM_PREFIX_CACHE_MODE=off

python benchmarks/serving_benchmark.py \
  benchmarks/configs/qwen35_vllm_prefix_cache.py
```

这个配置包含三种 prompt 场景：

- `shared-prefix`：共享一段系统提示/历史上下文，后缀按请求变化，用来模拟共享 system prompt 或多轮对话历史。
- `unique-prefix`：每个请求从开头就不同，作为 prefix cache 对照组。
- `identical`：保留旧 runner 的完全相同 prompt 行为，便于和历史数据对齐。

### 13.2 Chunked prefill on/off

Chunked prefill 实验使用长 prompt，并默认用 `unique_prefix` 场景降低 prefix cache 对 TTFT 的干扰。同样先重启 vLLM，再运行同一份配置。

开启 chunked prefill：

```bash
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

```bash
export VLLM_CHUNKED_PREFILL_MODE=on

python benchmarks/serving_benchmark.py \
  benchmarks/configs/qwen35_vllm_chunked_prefill.py
```

关闭 chunked prefill：

```bash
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

注意：Qwen3.5 这类带 Mamba/GDN 组件的模型在 vLLM 中如果开启 prefix caching，会默认使用 `mamba_cache_mode=align`；该模式要求 chunked prefill。因此本实验关闭 chunked prefill 时也关闭 prefix caching，避免服务启动阶段校验失败。

```bash
export VLLM_CHUNKED_PREFILL_MODE=off

python benchmarks/serving_benchmark.py \
  benchmarks/configs/qwen35_vllm_chunked_prefill.py
```

### 13.3 新增结果字段

`cases.jsonl`、`summary.csv` 和 `summary.json` 增加了这些字段：

- `prompt_scenario_id`：本 case 使用的 prompt 场景。
- `shared_prefix_tokens`：理论共享前缀 token 数；`unique_prefix` 为 `0`。
- `warmup_requests`：进入正式计时前用于预热或建 cache 的请求数。
- `cache_reset`：本 case 是否成功调用 vLLM `/reset_prefix_cache`。
- `prefix_cache_queries_delta`：正式 measured wave 期间 vLLM 查询 prefix cache 的 token 数增量。
- `prefix_cache_hits_delta`：正式 measured wave 期间命中的 cached token 数增量。
- `prefix_cache_hit_rate`：`prefix_cache_hits_delta / prefix_cache_queries_delta`，按 token 计。
- `metrics_error`：读取 `/metrics` 或 reset cache 失败时的诊断信息。

`requests.jsonl` 增加：

- `batch_index` 和 `request_index_in_batch`：定位请求属于哪个 wave。
- `is_warmup`：区分 warmup 请求和正式 measured 请求。
- `prompt_scenario_id`：便于按 prompt 场景过滤请求明细。

TTFT、TPOT、E2E、吞吐和 GPU memory 的含义保持不变；case 级吞吐和延迟只统计 `is_warmup=false` 的正式请求。prefix cache counter 也是在 warmup 之后、正式请求之前采样一次，在正式请求完成后再采样一次，因此表示 measured wave 的 cache 命中情况。
