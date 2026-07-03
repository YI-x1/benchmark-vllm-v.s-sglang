# Historical Results Archive

这里记录历史结果的位置和用途。不要把新的正式 benchmark 结果写到这里，也不要把 legacy 目录移动到新结果目录中。

## Legacy Results

历史 week1-week3 serving 结果保留在：

```text
legacy/benchmark_results/
```

重要 run：

```text
legacy/benchmark_results/runs/20260616_061028_qwen35-sglang-vllm-cudagraph-on/
legacy/benchmark_results/runs/20260615_045917_qwen35-vllm-prefix-cache-on/
legacy/benchmark_results/runs/20260615_035251_qwen35-vllm-prefix-cache-off/
legacy/benchmark_results/runs/20260610_033835_qwen35-vllm-chunked-prefill-on/
legacy/benchmark_results/runs/20260610_041305_qwen35-vllm-chunked-prefill-off/
legacy/benchmark_results/qwen35_full/qwen35_benchmark_20260603_070706.csv
legacy/benchmark_results/smoke/qwen35_benchmark_20260603_041124.csv
```

## Formal Week4 Results Before Cleanup

已有 week4 formal summary 保留在：

```text
results/summary/
```

这些文件仍属于新体系结果，可继续引用：

```text
formal_qwen25_7b_tool_v2_20260618_095003.*
formal_qwen25_7b_structured_ab_positive_v2_20260618_102104.*
formal_deepseek_r1_7b_stream_v2_20260618_095607.*
formal_qwen25_7b_stream_v2_20260618_102654.*
formal_qwen25_14b_tool_v2_len8192_20260622_040045.*
formal_qwq_32b_tool_v2_tp4_len8192_20260622_054540.*
formal_qwq_32b_stream_v2_tp4_len8192_20260622_060601.*
```

## Policy

- 新跑的 Matrix Runner 任务写入 `results/raw/`、`results/logs/`、`results/summary/`。
- 历史 legacy 数据只读，不再追加。
- 报告引用历史结果时，请同时写明 legacy run_id 和路径。
