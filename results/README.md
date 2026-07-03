# Results Layout

新 Matrix Runner 的产物统一放在本目录下。

## Active Results

```text
raw/<run_id>/      原始产物：case_meta.json、client.json、results.jsonl、gpu.csv
logs/<run_id>/     统一日志：server/client stdout/stderr
summary/           归一化汇总：<run_id>.csv 和 <run_id>.jsonl
startup_smoke/     大模型启动 smoke 记录
```

## Archive

```text
archive/           历史结果索引和说明
```

`archive/` 不存放新的正式结果。历史 legacy 结果继续保留在 `../legacy/benchmark_results/`，通过 `archive/README.md` 追溯。

## Naming

推荐 run_id：

```text
formal_<model>_<task>_<important_params>_<YYYYMMDD_HHMMSS>
smoke_<task>_<YYYYMMDD_HHMMSS>
debug_<task>_<YYYYMMDD_HHMMSS>
```

示例：

```text
formal_qwen25_7b_tool_v2_20260702_170000
formal_qwq_32b_stream_v2_tp4_len8192_20260702_180000
```
