# Results Layout

新 Matrix Runner 的产物统一放在本目录下。

## Active Results

```text
raw/<run_id>/      原始产物：case_meta.json、client.json、results.jsonl、gpu.csv
logs/<run_id>/     统一日志：server/client stdout/stderr
summary/           归一化汇总：<run_id>.csv 和 <run_id>.jsonl
startup_smoke/     大模型启动 smoke 记录
```

## Imported Week5 Benchmark Data

以下 run 从 `week5_eval_toolchain` 导入，只包含 Benchmark 数据本身：原始 JSON、case 级 metadata、预测 JSON（如有）和 summary CSV/JSONL。调研报告、报告草稿、run log 和人工结果摘要没有迁入。

| run_id | 类型 | config | raw | summary |
| --- | --- | --- | --- | --- |
| `formal_qwen25_7b_lm_eval_arc_hellaswag_0shot_chat_20260630_162918` | lm-eval 能力评测 | `../configs/tasks/week5-lm-eval-qwen25-7b-arc-hellaswag.json` | `raw/formal_qwen25_7b_lm_eval_arc_hellaswag_0shot_chat_20260630_162918/` | `summary/formal_qwen25_7b_lm_eval_arc_hellaswag_0shot_chat_20260630_162918.csv`, `summary/formal_qwen25_7b_lm_eval_arc_hellaswag_0shot_chat_20260630_162918.jsonl` |
| `formal_qwen25_7b_opencompass_arc_hellaswag_gen_chat_20260701_092235` | OpenCompass 生成式对照 | `../configs/tasks/week5-opencompass-qwen25-7b-arc-hellaswag-gen-chat.json` | `raw/formal_qwen25_7b_opencompass_arc_hellaswag_gen_chat_20260701_092235/` | `summary/formal_qwen25_7b_opencompass_arc_hellaswag_gen_chat_20260701_092235.csv`, `summary/formal_qwen25_7b_opencompass_arc_hellaswag_gen_chat_20260701_092235.jsonl` |
| `formal_qwen25_7b_vllm_serve_random_c16_20260702_033210` | vLLM serving 性能基线 | `../configs/tasks/week5-vllm-serve-random-qwen25-7b.json` | `raw/formal_qwen25_7b_vllm_serve_random_c16_20260702_033210/` | `summary/formal_qwen25_7b_vllm_serve_random_c16_20260702_033210.csv`, `summary/formal_qwen25_7b_vllm_serve_random_c16_20260702_033210.jsonl` |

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
formal_qwen25_7b_lm_eval_arc_hellaswag_0shot_chat_20260630_162918
formal_qwen25_7b_vllm_serve_random_c16_20260702_033210
```
