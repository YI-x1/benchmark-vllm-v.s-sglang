# 调研报告 3：推理引擎对工具调用与思考内容解析的支持

日期：2026-06-30

## 1. 摘要

本轮调研围绕两个能力展开：

- **工具调用支持**：推理引擎能否通过 OpenAI-compatible `tools` / `tool_choice` 接口，让模型稳定地产生可解析、符合 schema、语义正确的 `tool_calls`。
- **思考内容解析支持**：推理引擎能否在 streaming 模式下稳定区分 reasoning / `<think>` 内容和 final answer，并给出可用于延迟分析的时间点。

目前已有实测结论主要来自 **vLLM**。SGLang 在前三个 serving 性能任务中已纳入统一架构，但本轮工具调用与 reasoning stream 解析尚未完成同任务实测对比，因此本报告不将 SGLang 作为同等实验结论来源。

总体结论：

- vLLM 已具备较完整的工具调用和 reasoning parser 支持，包括 tool parser、named function / required function calling、structured outputs、reasoning parser 和 OpenAI-compatible streaming。
- 对 `Qwen2.5-7B-Instruct + hermes parser`，工具调用 JSON 解析非常稳定，`malformed_json_rate=0`，主要问题不是格式，而是 **参数语义匹配** 和少量 **调用时机错误**。
- 对 `DeepSeek-R1-Distill-Qwen-7B + deepseek_r1 parser`，stream reasoning 解析非常稳定，`parse_success_rate=1.0`、`parser_state_error_rate=0`，主要风险是 direct-answer 控制组仍会输出 reasoning，以及少量 `length_finish`。
- 对更大模型，当前主要问题不是下载或评测框架，而是 vLLM 启动参数与 A100 40GB 资源不匹配，尤其是 `max_model_len`、KV cache、TP 切分和 FP8 runtime 兼容性。

## 2. 评测范围

### 2.1 已实测模型

| 模型 | 任务 | 引擎 | Parser / 模式 |
| --- | --- | --- | --- |
| `Qwen2.5-7B-Instruct` | tool-call v2 | vLLM | `--tool-call-parser hermes` |
| `Qwen2.5-7B-Instruct` | plain stream 对照 | vLLM | 无 reasoning parser |
| `DeepSeek-R1-Distill-Qwen-7B` | reasoning stream v2 | vLLM | `--reasoning-parser deepseek_r1` |
| `Qwen3.5-4B` | smoke / 框架验证 | vLLM | `qwen3_xml` / `qwen3` |

### 2.2 已准备但未完成正式对比的模型

| 模型 | 当前状态 | 说明 |
| --- | --- | --- |
| `Qwen2.5-14B-Instruct` | 权重 READY，启动参数需调整 | 不能使用原始 `32768` 上下文配置 |
| `QwQ-32B` | 权重 READY，启动参数需调整 | 建议 `max_model_len=8192`，TP=2/4 |
| `GLM-4.5-Air-FP8` | 权重 READY，但启动 smoke 未 clean 通过 | FP8 Marlin / compressed-tensors runtime 初始化失败 |

### 2.3 不在本报告内下结论的范围

- 多轮 tool calling 尚未正式评测。
- GuideLLM 并发性能指标尚未与工具调用语义指标合并。
- SGLang 的工具调用和 reasoning parser 同任务对比尚未完成。

## 3. 评测架构

本轮复用了已有 serving benchmark 架构，并补充了两个语义 evaluator：

```text
Matrix Runner
  -> vLLM server manager
  -> tool_call_evaluator.py
  -> reasoning_stream_evaluator.py
  -> normalize_results.py
```

各组件职责：

| 组件 | 职责 |
| --- | --- |
| `Matrix Runner` | 展开 case matrix，启动/停止 vLLM，等待 `/v1/models` ready，保存 raw artifacts 和 GPU metrics |
| `tool_call_evaluator.py` | BFCL-style 工具调用评分，判断调用时机、tool name、schema、参数 exact/semantic match |
| `reasoning_stream_evaluator.py` | 逐 chunk 读取 streaming response，解析 `delta.reasoning` / `delta.content` 或 raw `<think>` 标签 |
| `normalize_results.py` | 将性能、工具调用、stream parser 指标统一输出到 JSONL/CSV |

## 4. 工具调用支持调研

### 4.1 vLLM 支持方式

vLLM 对 OpenAI-compatible tool calling 的支持包括：

- `tools` 参数传入 function schema。
- `tool_choice="auto"`：模型自由决定是否调用工具、调用哪个工具、生成什么参数。
- named function calling：指定 `{"type": "function", "function": {"name": "..."}}`，vLLM 会使用 structured outputs backend 约束参数 schema。
- `tool_choice="required"`：要求必须产生工具调用，同样走 schema-constrained 路径。
- `--tool-call-parser`：选择模型输出格式对应的 parser，例如 `hermes`、`qwen3_xml`、`glm45` 等。

需要注意：

- vLLM 文档说明 OpenAI-style `strict=true` 字段当前会被接受，但在 `auto` 模式下不产生实际 constrained decoding 效果。
- `auto` 模式是最接近真实线上行为的端到端工具调用能力。
- named function / oracle constrained 模式适合隔离 schema-constrained argument generation，但不代表真实工具选择能力。

### 4.2 数据集

工具调用 v2 数据集：

```text
data/tool_call_eval/tool_call_cases_v2.jsonl
```

共 125 条，类别分布如下：

| 类别 | 数量 |
| --- | ---: |
| `single_tool_call` | 16 |
| `multi_tool_candidate` | 18 |
| `no_tool` | 15 |
| `required_missing` | 16 |
| `array_argument` | 14 |
| `nested_object` | 8 |
| `nested_array` | 4 |
| `amount_format` | 10 |
| `date_format` | 8 |
| `format_sensitive` | 10 |
| `number_format` | 6 |
| **合计** | **125** |

覆盖点：

- 单工具调用
- 多工具候选选择
- no-tool 普通问答
- required 参数缺失
- enum / 类型约束
- nested object
- array / nested array
- 日期、城市、金额、邮箱、订单号、手机号、布尔字段等格式敏感参数

### 4.3 指标定义

| 指标 | 含义 |
| --- | --- |
| `tool_call_accuracy` | 调用时机、tool name、schema、参数语义均正确的整体准确率 |
| `tool_name_accuracy` | 正例中 tool name 是否正确 |
| `schema_match_rate` | arguments 是否符合 JSON Schema |
| `argument_exact_match` | arguments 是否与期望完全一致 |
| `argument_semantic_match` | arguments 归一化后是否语义一致 |
| `tool_selection_precision` | 模型预测调用工具时，确实应该调用的比例 |
| `tool_selection_recall` | 应该调用工具时，模型实际调用的比例 |
| `no_tool_accuracy` | 不应调用工具时，模型没有调用的比例 |
| `malformed_json_rate` | tool arguments 无法 JSON 解析的比例 |
| `parse_failure_rate` | evaluator / parser 无法解析 tool call 的比例 |

### 4.4 Qwen2.5-7B 工具调用结果

运行产物：

```text
results/raw/formal_qwen25_7b_tool_v2_20260618_095003
results/summary/formal_qwen25_7b_tool_v2_20260618_095003.jsonl
```

| 指标 | auto | oracle_constrained |
| --- | ---: | ---: |
| `case_count` | 125 | 125 |
| `tool_call_accuracy` | 0.7120 | 0.7040 |
| `tool_name_accuracy` | 1.0000 | 1.0000 |
| `schema_match_rate` | 0.9681 | 1.0000 |
| `argument_exact_match` | 0.6489 | 0.6064 |
| `argument_semantic_match` | 0.6489 | 0.6064 |
| `tool_selection_precision` | 0.9691 | 1.0000 |
| `tool_selection_recall` | 1.0000 | 1.0000 |
| `no_tool_accuracy` | 0.9032 | 1.0000 |
| `malformed_json_rate` | 0.0000 | 0.0000 |
| `parse_failure_rate` | 0.0000 | 0.0000 |
| `elapsed_avg_ms` | 629.5 | 523.8 |
| `elapsed_p50_ms` | 513.5 | 372.1 |

解读：

- `auto` 是端到端工具调用能力，应作为主指标。
- Qwen2.5-7B 在 vLLM `hermes` parser 下没有出现 malformed JSON，也没有 parse failure，说明格式和 parser 稳定性很好。
- `tool_name_accuracy=1.0`，说明在正例中工具名选择稳定。
- `tool_call_accuracy=0.712` 明显低于 `tool_name_accuracy`，说明失败主要来自参数语义，而不是工具选择。
- `oracle_constrained` 的 schema match 到 1.0，但 argument semantic match 反而较低，说明 schema/grammar 约束只能保证格式合法，不能保证抽取语义正确。

### 4.5 Structured / Grammar-guided A/B

正例子集产物：

```text
results/summary/formal_qwen25_7b_structured_ab_positive_v2_20260618_102104.jsonl
```

| 指标 | auto positive-only | structured named-function |
| --- | ---: | ---: |
| `case_count` | 94 | 94 |
| `tool_call_accuracy` | 0.6489 | 0.6064 |
| `schema_match_rate` | 0.9681 | 1.0000 |
| `argument_exact_match` | 0.6489 | 0.6064 |
| `argument_semantic_match` | 0.6489 | 0.6064 |
| `malformed_json_rate` | 0.0000 | 0.0000 |
| `parse_failure_rate` | 0.0000 | 0.0000 |
| `elapsed_avg_ms` | 559.6 | 427.4 |
| `elapsed_p50_ms` | 512.6 | 360.2 |

结论：

- structured / named-function 路径提升了 schema 合法性。
- 但它没有提升参数语义正确率。
- 这说明本轮工具调用瓶颈不是 JSON 格式，而是模型从自然语言中抽取正确业务参数的能力。

## 5. 思考内容解析支持调研

### 5.1 vLLM 支持方式

vLLM reasoning parser 支持 reasoning 模型将输出拆成两个通道：

```text
delta.reasoning  -> 思考内容
delta.content    -> 最终答案
```

对于 raw `<think>` 输出，评测 harness 也实现了状态机解析：

```text
BEFORE_THINK -> IN_THINK -> AFTER_THINK -> IN_ANSWER
```

并支持 chunk 边界切开 `<think>` 或 `</think>` 标签的情况。

### 5.2 数据集

Reasoning stream v2 数据集：

```text
data/reasoning_stream_eval/reasoning_stream_cases_v2.jsonl
```

共 60 条，类别分布如下：

| 类别 | 数量 |
| --- | ---: |
| `direct_answer` | 15 |
| `reasoning_math` | 12 |
| `reasoning_logic` | 10 |
| `reasoning_code` | 8 |
| `reasoning_date` | 8 |
| `reasoning_planning` | 7 |
| **合计** | **60** |

### 5.3 指标定义

| 指标 | 含义 |
| --- | --- |
| `policy_success_rate` | 是否满足 case 的输出策略，例如需要 final answer、是否允许 reasoning |
| `parse_success_rate` | stream parser 是否成功处理完整响应 |
| `parser_state_error_rate` | 状态机是否进入异常状态 |
| `malformed_think_tag_rate` | `<think>` / `</think>` 标签畸形比例 |
| `missing_think_open_rate` | raw tag 模式下缺少 `<think>` 的比例 |
| `missing_think_close_rate` | raw tag 模式下缺少 `</think>` 的比例 |
| `interleaved_answer_before_think_close_rate` | final answer 在 reasoning 关闭前出现的比例 |
| `length_finish_rate` | stream 因 `finish_reason=length` 结束的比例 |
| `unexpected_think_rate` | direct-answer 控制组中仍输出 reasoning 的比例 |
| `first_think_token_avg_ms` | 第一个 reasoning token 到达平均时间 |
| `think_end_avg_ms` | reasoning 结束平均时间 |
| `final_answer_start_avg_ms` | final answer 开始平均时间 |
| `total_latency_avg_ms` | 单请求串行 streaming 总耗时平均值 |

### 5.4 DeepSeek-R1-Distill-Qwen-7B 结果

运行产物：

```text
results/raw/formal_deepseek_r1_7b_stream_v2_20260618_095607
results/summary/formal_deepseek_r1_7b_stream_v2_20260618_095607.jsonl
```

| 指标 | budget64 | budget128 |
| --- | ---: | ---: |
| `case_count` | 60 | 60 |
| `policy_success_rate` | 1.0000 | 1.0000 |
| `parse_success_rate` | 1.0000 | 1.0000 |
| `malformed_think_tag_rate` | 0.0000 | 0.0000 |
| `missing_think_open_rate` | 0.0000 | 0.0000 |
| `missing_think_close_rate` | 0.0000 | 0.0000 |
| `interleaved_answer_before_think_close_rate` | 0.0000 | 0.0000 |
| `parser_state_error_rate` | 0.0000 | 0.0000 |
| `length_finish_rate` | 0.0500 | 0.0500 |
| `unexpected_think_rate` | 0.2500 | 0.2500 |
| `first_think_token_avg_ms` | 32.5 | 32.0 |
| `think_end_avg_ms` | 169.4 | 283.0 |
| `final_answer_start_avg_ms` | 169.4 | 283.0 |
| `total_latency_avg_ms` | 2180.1 | 2111.8 |

解读：

- `deepseek_r1` parser 在本轮数据集上表现稳定，解析成功率 1.0，状态机错误为 0。
- `thinking_token_budget` 能有效控制 reasoning 到 final answer 的切换。
- `budget128` 的 `think_end_avg_ms` 高于 `budget64`，符合更大 thinking budget 允许更长思考的预期。
- `unexpected_think_rate=0.25` 说明 direct-answer 控制组中仍有 reasoning 内容，对“只输出最终答案”的产品场景需要额外约束。
- `length_finish_rate=0.05` 说明少量 case 仍触发长度结束，需要在正式服务中保留该指标。

### 5.5 Qwen2.5-7B plain stream 对照

运行产物：

```text
results/summary/formal_qwen25_7b_stream_v2_20260618_102654.jsonl
```

| 指标 | Qwen2.5 plain stream |
| --- | ---: |
| `case_count` | 60 |
| `policy_success_rate` | 0.2500 |
| `parse_success_rate` | 1.0000 |
| `parser_state_error_rate` | 0.0000 |
| `first_think_token_avg_ms` | n/a |
| `final_answer_start_avg_ms` | 87.8 |
| `total_latency_avg_ms` | 1730.5 |

解读：

- Qwen2.5 plain stream 能被 harness 正常解析，但它不是 reasoning parser 模型输出，没有 `delta.reasoning`。
- policy success 只有 0.25，主要是 direct-answer 控制组通过，而 reasoning-required case 不满足 expected policy。
- 这说明 stream parser harness 能区分“普通流式输出”和“reasoning stream 输出”，不会把普通 content 误判成 reasoning。

## 6. 大模型启动问题

除 7B 正式候选外，还尝试了更大模型，主要问题如下：

### 6.1 Qwen2.5-14B-Instruct

原始配置：

```text
max_model_len=32768
TP=1
gpu_memory_utilization=0.80
```

失败原因：

```text
32768 token 至少需要约 6.0 GiB KV cache
当前配置下可用 KV cache 只有约 2.51 GiB
vLLM 估算最大上下文约 13680 tokens
```

已验证可启动参数：

```text
max_model_len=16384, gpu_memory_utilization=0.95, TP=1
max_model_len=8192,  gpu_memory_utilization=0.90, TP=1
```

结论：Qwen2.5-14B 可跑，但不能沿用 32768 上下文配置。

### 6.2 QwQ-32B

原始配置：

```text
max_model_len=32768
TP=2
gpu_memory_utilization=0.80
```

失败原因：

```text
No available memory for the cache blocks
```

已验证可启动参数：

```text
max_model_len=8192, gpu_memory_utilization=0.90, TP=2
max_model_len=8192, gpu_memory_utilization=0.90, TP=4
```

结论：QwQ-32B 可跑，但需要降低上下文长度并提高显存预算；TP=4 的 KV cache 余量更充足。

### 6.3 GLM-4.5-Air-FP8

权重完整，47/47 shards 可加载，但 worker 初始化失败。日志特征：

```text
Resolved architecture: Glm4MoeForCausalLM
quantization=compressed-tensors
使用 MARLIN Fp8 MoE backend
A100 没有原生 FP8 compute
WorkerProc initialization failed
```

结论：GLM-4.5-Air-FP8 当前更像 runtime / FP8 Marlin / compressed-tensors 兼容性问题，不建议在 clean startup smoke 通过前纳入正式对比。

## 7. 主要问题与风险

### 7.1 工具调用

- vLLM parser 和 JSON 格式稳定，但参数语义仍是主要失败来源。
- schema-constrained generation 不能替代语义理解。
- `oracle_constrained` 不应作为真实工具选择能力指标，因为它使用 expected tool name。
- required missing 场景仍需要重点关注，模型可能在信息不足时猜测参数并调用工具。

### 7.2 思考内容解析

- vLLM reasoning parser 对 DeepSeek-R1-Distill 稳定。
- direct-answer 场景仍可能输出 reasoning，产品层如果要求“只显示答案”，需要额外 prompt 或 server/client 策略。
- `length_finish_rate` 虽低但不能忽略，尤其在长 reasoning / code reasoning 场景下。

### 7.3 大模型服务

- 7B 级模型可以较顺利在单卡 A100 40GB 上跑。
- 14B/32B 不能直接沿用 7B 的 `max_model_len=32768` 配置。
- FP8 MoE 模型需要单独验证 vLLM runtime 兼容性。

## 8. 建议

1. **正式 tool-call 主线优先使用 `Qwen2.5-7B-Instruct` 继续迭代数据集和评测逻辑。**  
   当前格式稳定，适合作为工具调用 benchmark 的 baseline。

2. **增加更强的参数语义归一化和失败分类。**  
   例如中英文城市、日期相对表达、金额/币种别名、时间窗口中文枚举等。

3. **补同任务模型对比。**  
   下一步建议使用调整后的启动参数跑：
   - `Qwen2.5-14B-Instruct` tool-call
   - `QwQ-32B` reasoning stream

4. **暂缓 GLM-4.5-Air-FP8 正式评测。**  
   先做 clean startup smoke，重点排查 `--enforce-eager`、更低 `max_model_len`、TP=8、CUDA graph 和 FP8 Marlin 相关参数。

5. **合并 GuideLLM 性能指标。**  
   当前 evaluator 记录的是串行单请求 elapsed，不等价于并发 serving 性能。最终报告应将 GuideLLM 的 TTFT、ITL/TPOT、throughput 与语义正确性合并。

6. **增加 repeat。**  
   当前 v2 已有较充分 case 数，但每条 case 仍主要是单次执行。建议正式发布前增加 3-5 次 repeat，降低模型输出和 serving 抖动带来的偶然性。

## 9. 结论

本轮调研说明：

- vLLM 对工具调用和 reasoning stream 的基础支持已经可用，并能接入统一 Matrix Runner。
- 工具调用方面，`Qwen2.5-7B + hermes parser` 的格式稳定性很好，主要瓶颈是参数语义正确性。
- 思考内容解析方面，`DeepSeek-R1-Distill + deepseek_r1 parser` 的 stream 解析稳定性很好，主要风险是 direct-answer 场景仍输出 reasoning 和少量 length finish。
- 更大模型不是评测框架问题，而是服务参数和硬件资源问题，需要按模型规模重新配置 `max_model_len`、TP 和 GPU memory utilization。

因此，当前系统已经具备继续扩展为正式 benchmark 的基础；下一阶段应聚焦在同任务多模型对比、性能指标合并、失败样本归因和 repeat 稳定性评估。
