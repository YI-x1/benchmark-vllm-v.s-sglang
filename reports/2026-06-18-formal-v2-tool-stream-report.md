# Formal V2 Tool-call And Stream Evaluation Report

Date: 2026-06-18

## Scope

- Tool-call formal model: `Qwen2.5-7B-Instruct` with vLLM `hermes` tool parser.
- Stream formal model: `DeepSeek-R1-Distill-Qwen-7B` with vLLM `deepseek_r1` reasoning parser.
- Same-task stream comparison: `Qwen2.5-7B-Instruct` was also run on the stream harness without a reasoning parser.
- DeepSeek-R1-Distill tool-call was not run as a formal comparison because current vLLM docs mark DeepSeek R1 series tool calling unsupported.

## Artifacts

| Run | Path |
| --- | --- |
| Qwen tool-call v2 raw | `results/raw/formal_qwen25_7b_tool_v2_20260618_095003` |
| Qwen tool-call v2 summary | `results/summary/formal_qwen25_7b_tool_v2_20260618_095003.jsonl` |
| Qwen structured A/B raw | `results/raw/formal_qwen25_7b_structured_ab_positive_v2_20260618_102104` |
| Qwen structured A/B summary | `results/summary/formal_qwen25_7b_structured_ab_positive_v2_20260618_102104.jsonl` |
| DeepSeek stream v2 raw | `results/raw/formal_deepseek_r1_7b_stream_v2_20260618_095607` |
| DeepSeek stream v2 summary | `results/summary/formal_deepseek_r1_7b_stream_v2_20260618_095607.jsonl` |
| Qwen stream v2 raw | `results/raw/formal_qwen25_7b_stream_v2_20260618_102654` |
| Qwen stream v2 summary | `results/summary/formal_qwen25_7b_stream_v2_20260618_102654.jsonl` |
| Failure case analysis | `reports/2026-06-18-formal-v2-failure-case-analysis.md` |

## Qwen2.5-7B Tool-call V2

| Metric | auto | oracle_constrained |
| --- | ---: | ---: |
| `case_count` | 125.0000 | 125.0000 |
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
| `elapsed_avg_ms` | 629.4762 | 523.7839 |
| `elapsed_p50_ms` | 513.4880 | 372.1440 |

Key reading:

- `auto` is the end-to-end tool-call result and should be the primary quality signal.
- JSON/parser stability is strong: malformed JSON and parse failure are both 0.
- Main gap is argument semantic correctness, not tool name selection.

## Positive-only Structured / Grammar-guided A/B

This isolates positive cases only. The B group uses vLLM named-function constrained generation, which routes through structured outputs/schema constraints. It does not measure no-tool behavior.

| Metric | no-grammar auto | grammar/structured named-function |
| --- | ---: | ---: |
| `case_count` | 94.0000 | 94.0000 |
| `tool_call_accuracy` | 0.6489 | 0.6064 |
| `schema_match_rate` | 0.9681 | 1.0000 |
| `argument_exact_match` | 0.6489 | 0.6064 |
| `argument_semantic_match` | 0.6489 | 0.6064 |
| `malformed_json_rate` | 0.0000 | 0.0000 |
| `parse_failure_rate` | 0.0000 | 0.0000 |
| `elapsed_avg_ms` | 559.5837 | 427.3819 |
| `elapsed_p50_ms` | 512.5700 | 360.2380 |

Key reading:

- Structured/named-function mode improved schema validity to 1.0 and had lower observed single-request elapsed time in this run.
- It did not improve argument semantic accuracy; semantic match was lower than auto on this dataset.
- This confirms grammar/schema constraints solve format/schema reliability, not semantic extraction by themselves.

## Stream Reasoning Same-task Comparison

| Metric | Qwen2.5 plain stream | DeepSeek budget64 | DeepSeek budget128 |
| --- | ---: | ---: | ---: |
| `case_count` | 60.0000 | 60.0000 | 60.0000 |
| `policy_success_rate` | 0.2500 | 1.0000 | 1.0000 |
| `parse_success_rate` | 1.0000 | 1.0000 | 1.0000 |
| `parser_state_error_rate` | 0.0000 | 0.0000 | 0.0000 |
| `malformed_think_tag_rate` | 0.0000 | 0.0000 | 0.0000 |
| `missing_think_open_rate` | 0.0000 | 0.0000 | 0.0000 |
| `missing_think_close_rate` | 0.0000 | 0.0000 | 0.0000 |
| `length_finish_rate` | 0.0000 | 0.0500 | 0.0500 |
| `unexpected_think_rate` | 0.0000 | 0.2500 | 0.2500 |
| `first_think_token_avg_ms` | n/a | 32.5212 | 32.0077 |
| `think_end_avg_ms` | n/a | 169.4383 | 282.9756 |
| `final_answer_start_avg_ms` | 87.7648 | 169.4383 | 282.9756 |
| `total_latency_avg_ms` | 1730.4941 | 2180.0588 | 2111.7588 |

Key reading:

- Qwen2.5 plain stream parses technically, but it is not a reasoning model and does not expose reasoning content; policy success is only 0.25 because direct-answer controls pass while reasoning-required cases do not.
- DeepSeek-R1-Distill stream parser is stable: parse success is 1.0 and parser state errors are 0.
- DeepSeek still emits reasoning on direct-answer controls, so unexpected think remains 0.25.

## DeepSeek-R1-Distill Tool-call Support Decision

- vLLM `reasoning_outputs.md` marks DeepSeek R1 series tool calling as unsupported.
- vLLM `tool_calling.md` lists DeepSeek-V3/R1-0528 under `deepseek_v3`, but not DeepSeek-R1-Distill-Qwen-7B.
- The downloaded Distill tokenizer contains tool-call template fragments, but there is no documented vLLM parser/template combination for this model as a formal tool-call target.
- Therefore DeepSeek-R1-Distill was not used for formal tool-call comparison in this round.

## Failure Classification Summary

Detailed failure report: `reports/2026-06-18-formal-v2-failure-case-analysis.md`

- Qwen tool-call failures are dominated by `argument_semantic_mismatch`.
- Smaller error classes include schema mismatch and call timing errors in auto mode.
- DeepSeek stream anomalies are dominated by direct-answer cases that still produce reasoning and a small number of length-finished responses.

## Recommended Next Steps

1. Add a true second tool-call model with documented vLLM parser support, such as `Qwen2.5-14B-Instruct` or GLM-4.5, for same-task tool-call comparison.
2. Add `QwQ-32B` or `Qwen3-8B` for same-task stream comparison against DeepSeek.
3. Add repeats in Matrix Runner or task configs to reduce run-to-run variance.
4. Merge GuideLLM performance metrics with evaluator metrics for final serving-quality report.
