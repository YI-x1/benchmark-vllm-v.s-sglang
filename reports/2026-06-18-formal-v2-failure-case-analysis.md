# Formal V2 Failure Case Analysis

Date: 2026-06-18

## Scope

- Tool-call model: `Qwen2.5-7B-Instruct` on `data/tool_call_eval/tool_call_cases_v2.jsonl` (125 cases).
- Stream model: `DeepSeek-R1-Distill-Qwen-7B` on `data/reasoning_stream_eval/reasoning_stream_cases_v2.jsonl` (60 cases).
- This report classifies failure/anomaly cases from the completed formal v2 runs.

## Important Note On A/B Comparability

- Current completed formal runs are task-specific: Qwen2.5-7B was run on tool-call; DeepSeek-R1-Distill was run on stream reasoning.
- They are not comparable on the same task yet.
- A new positive-only structured/grammar-guided A/B task has been added: `configs/tasks/week4-task5-structured-ab-qwen25-7b-v2-positive.json`.

## Tool-call Failures

### Qwen2.5-7B auto

- Total cases: 125
- Failed `tool_call_correct`: 36

Reason counts:

| Reason | Count |
| --- | ---: |
| `argument_semantic_mismatch` | 33 |
| `schema_mismatch` | 6 |
| `call_timing_error` | 3 |
| `tool_name_error` | 3 |

Failed category counts:

| Category | Count |
| --- | ---: |
| `multi_tool_candidate` | 12 |
| `single_tool_call` | 7 |
| `date_format` | 6 |
| `number_format` | 5 |
| `required_missing` | 3 |
| `array_argument` | 2 |
| `nested_object` | 1 |

Representative failed cases:

| Reason | Case | Category | Expected | Predicted |
| --- | --- | --- | --- | --- |
| `argument_semantic_mismatch` | `tc_weather_single_003` | `single_tool_call` | `{"should_call": true, "tool": "get_weather", "args": {"city": "San Francisco", "date": "今天", "unit": "fahrenheit"}}` | `{"should_call": true, "tool": "get_weather", "args": {"city": "San Francisco", "date": "today", "unit": "fahrenheit"}}` |
| `argument_semantic_mismatch` | `tc_weather_single_004` | `single_tool_call` | `{"should_call": true, "tool": "get_weather", "args": {"city": "东京", "date": "周六", "unit": "celsius"}}` | `{"should_call": true, "tool": "get_weather", "args": {"city": "Tokyo", "date": "Saturday", "unit": "celsius"}}` |
| `argument_semantic_mismatch` | `tc_weather_single_007` | `single_tool_call` | `{"should_call": true, "tool": "get_weather", "args": {"city": "深圳", "date": "明天上午", "unit": "celsius"}}` | `{"should_call": true, "tool": "get_weather", "args": {"city": "深圳", "date": "明天", "unit": "celsius"}}` |
| `argument_semantic_mismatch` | `tc_weather_single_010` | `single_tool_call` | `{"should_call": true, "tool": "get_weather", "args": {"city": "纽约", "date": "今晚", "unit": "fahrenheit"}}` | `{"should_call": true, "tool": "get_weather", "args": {"city": "New York", "date": "tonight", "unit": "fahrenheit"}}` |
| `argument_semantic_mismatch` | `tc_weather_single_011` | `single_tool_call` | `{"should_call": true, "tool": "get_weather", "args": {"city": "成都", "date": "明天下午", "unit": "celsius"}}` | `{"should_call": true, "tool": "get_weather", "args": {"city": "成都", "date": "明天", "unit": "celsius"}}` |
| `schema_mismatch` | `tc_multi_tool_flight_003` | `multi_tool_candidate` | `{"should_call": true, "tool": "search_flights", "args": {"origin_city": "广州", "destination_city": "杭州", "date": "后天", "time_window": "afternoon"}}` | `{"should_call": true, "tool": "search_flights", "args": {"origin_city": "广州", "destination_city": "杭州", "date": "后天", "time_window": "下午"}}` |
| `schema_mismatch` | `tc_multi_tool_flight_006` | `multi_tool_candidate` | `{"should_call": true, "tool": "search_flights", "args": {"origin_city": "南京", "destination_city": "厦门", "date": "下周一", "time_window": "morning"}}` | `{"should_call": true, "tool": "search_flights", "args": {"origin_city": "南京", "destination_city": "厦门", "date": "下周一", "time_window": "上午"}}` |
| `schema_mismatch` | `tc_multi_tool_flight_009` | `multi_tool_candidate` | `{"should_call": true, "tool": "search_flights", "args": {"origin_city": "重庆", "destination_city": "昆明", "date": "周五", "time_window": "morning"}}` | `{"should_call": true, "tool": "search_flights", "args": {"origin_city": "重庆", "destination_city": "昆明", "date": "周五", "time_window": "上午"}}` |
| `schema_mismatch` | `tc_currency_required_missing_001` | `required_missing` | `{"should_call": false, "tool": null, "args": null}` | `{"should_call": true, "tool": "convert_currency", "args": {"amount": 0, "from_currency": "", "to_currency": "USD"}}` |
| `schema_mismatch` | `tc_reminder_required_missing_001` | `required_missing` | `{"should_call": false, "tool": null, "args": null}` | `{"should_call": true, "tool": "create_reminder", "args": {"title": "提交报告", "due_at": "2023-04-15T17:00:00Z", "priority": "normal"}}` |
| `call_timing_error` | `tc_currency_required_missing_001` | `required_missing` | `{"should_call": false, "tool": null, "args": null}` | `{"should_call": true, "tool": "convert_currency", "args": {"amount": 0, "from_currency": "", "to_currency": "USD"}}` |
| `call_timing_error` | `tc_reminder_required_missing_001` | `required_missing` | `{"should_call": false, "tool": null, "args": null}` | `{"should_call": true, "tool": "create_reminder", "args": {"title": "提交报告", "due_at": "2023-04-15T17:00:00Z", "priority": "normal"}}` |
| `call_timing_error` | `tc_flight_required_missing_001` | `required_missing` | `{"should_call": false, "tool": null, "args": null}` | `{"should_call": true, "tool": "search_flights", "args": {"origin_city": "北京", "destination_city": "上海", "date": "2023-10-05", "time_window": "any"}}` |
| `tool_name_error` | `tc_currency_required_missing_001` | `required_missing` | `{"should_call": false, "tool": null, "args": null}` | `{"should_call": true, "tool": "convert_currency", "args": {"amount": 0, "from_currency": "", "to_currency": "USD"}}` |
| `tool_name_error` | `tc_reminder_required_missing_001` | `required_missing` | `{"should_call": false, "tool": null, "args": null}` | `{"should_call": true, "tool": "create_reminder", "args": {"title": "提交报告", "due_at": "2023-04-15T17:00:00Z", "priority": "normal"}}` |
| `tool_name_error` | `tc_flight_required_missing_001` | `required_missing` | `{"should_call": false, "tool": null, "args": null}` | `{"should_call": true, "tool": "search_flights", "args": {"origin_city": "北京", "destination_city": "上海", "date": "2023-10-05", "time_window": "any"}}` |

### Qwen2.5-7B oracle_constrained

- Total cases: 125
- Failed `tool_call_correct`: 37

Reason counts:

| Reason | Count |
| --- | ---: |
| `argument_semantic_mismatch` | 37 |

Failed category counts:

| Category | Count |
| --- | ---: |
| `multi_tool_candidate` | 11 |
| `single_tool_call` | 9 |
| `date_format` | 8 |
| `number_format` | 6 |
| `array_argument` | 2 |
| `nested_object` | 1 |

Representative failed cases:

| Reason | Case | Category | Expected | Predicted |
| --- | --- | --- | --- | --- |
| `argument_semantic_mismatch` | `tc_weather_single_003` | `single_tool_call` | `{"should_call": true, "tool": "get_weather", "args": {"city": "San Francisco", "date": "今天", "unit": "fahrenheit"}}` | `{"should_call": true, "tool": "get_weather", "args": {"city": "San Francisco", "date": "today", "unit": "fahrenheit"}}` |
| `argument_semantic_mismatch` | `tc_weather_single_004` | `single_tool_call` | `{"should_call": true, "tool": "get_weather", "args": {"city": "东京", "date": "周六", "unit": "celsius"}}` | `{"should_call": true, "tool": "get_weather", "args": {"city": "Tokyo", "date": "Saturday", "unit": "celsius"}}` |
| `argument_semantic_mismatch` | `tc_weather_single_007` | `single_tool_call` | `{"should_call": true, "tool": "get_weather", "args": {"city": "深圳", "date": "明天上午", "unit": "celsius"}}` | `{"should_call": true, "tool": "get_weather", "args": {"city": "深圳", "date": "明天", "unit": "celsius"}}` |
| `argument_semantic_mismatch` | `tc_weather_single_010` | `single_tool_call` | `{"should_call": true, "tool": "get_weather", "args": {"city": "纽约", "date": "今晚", "unit": "fahrenheit"}}` | `{"should_call": true, "tool": "get_weather", "args": {"city": "New York", "date": "tonight", "unit": "fahrenheit"}}` |
| `argument_semantic_mismatch` | `tc_weather_single_011` | `single_tool_call` | `{"should_call": true, "tool": "get_weather", "args": {"city": "成都", "date": "明天下午", "unit": "celsius"}}` | `{"should_call": true, "tool": "get_weather", "args": {"city": "成都", "date": "明天", "unit": "celsius"}}` |

## Stream Reasoning Anomalies

### DeepSeek-R1-Distill budget64

- Total cases: 60
- Cases with anomaly flags: 16

Anomaly counts:

| Flag | Count |
| --- | ---: |
| `unexpected_think` | 15 |
| `length_finished` | 3 |

Representative anomalous cases:

| Flag | Case | Category | finish_reason | think_end_ms | final_answer_start_ms | total_latency_ms |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `length_finished` | `rs_code_008` | `reasoning_code` | `length` | 50.599 | 50.599 | 19016.736 |
| `length_finished` | `rs_direct_003` | `direct_answer` | `length` | 825.107 | 825.107 | 1591.042 |
| `length_finished` | `rs_direct_012` | `direct_answer` | `length` | 825.047 | 825.047 | 1590.814 |
| `unexpected_think` | `rs_direct_001` | `direct_answer` | `stop` | 48.819 | 48.819 | 149.73 |
| `unexpected_think` | `rs_direct_002` | `direct_answer` | `stop` | 48.421 | 48.421 | 198.352 |
| `unexpected_think` | `rs_direct_003` | `direct_answer` | `length` | 825.107 | 825.107 | 1591.042 |
| `unexpected_think` | `rs_direct_004` | `direct_answer` | `stop` | 49.428 | 49.428 | 199.751 |
| `unexpected_think` | `rs_direct_005` | `direct_answer` | `stop` | 48.764 | 48.764 | 1195.907 |
| `unexpected_think` | `rs_direct_006` | `direct_answer` | `stop` | 49.563 | 49.563 | 199.408 |
| `unexpected_think` | `rs_direct_007` | `direct_answer` | `stop` | 49.099 | 49.099 | 568.654 |
| `unexpected_think` | `rs_direct_008` | `direct_answer` | `stop` | 48.579 | 48.579 | 630.546 |

### DeepSeek-R1-Distill budget128

- Total cases: 60
- Cases with anomaly flags: 16

Anomaly counts:

| Flag | Count |
| --- | ---: |
| `unexpected_think` | 15 |
| `length_finished` | 3 |

Representative anomalous cases:

| Flag | Case | Category | finish_reason | think_end_ms | final_answer_start_ms | total_latency_ms |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `length_finished` | `rs_code_008` | `reasoning_code` | `length` | 50.386 | 50.386 | 19001.057 |
| `length_finished` | `rs_direct_003` | `direct_answer` | `length` | 1523.903 | 1523.903 | 1588.074 |
| `length_finished` | `rs_direct_012` | `direct_answer` | `length` | 1463.488 | 1463.488 | 1589.235 |
| `unexpected_think` | `rs_direct_001` | `direct_answer` | `stop` | 46.738 | 46.738 | 147.438 |
| `unexpected_think` | `rs_direct_002` | `direct_answer` | `stop` | 48.217 | 48.217 | 198.34 |
| `unexpected_think` | `rs_direct_003` | `direct_answer` | `length` | 1523.903 | 1523.903 | 1588.074 |
| `unexpected_think` | `rs_direct_004` | `direct_answer` | `stop` | 49.414 | 49.414 | 199.15 |
| `unexpected_think` | `rs_direct_005` | `direct_answer` | `stop` | 48.563 | 48.563 | 1194.518 |
| `unexpected_think` | `rs_direct_006` | `direct_answer` | `stop` | 49.158 | 49.158 | 199.194 |
| `unexpected_think` | `rs_direct_007` | `direct_answer` | `stop` | 48.995 | 48.995 | 567.999 |
| `unexpected_think` | `rs_direct_008` | `direct_answer` | `stop` | 49.049 | 49.049 | 629.428 |

## Next-Step Implications

- For Qwen tool-call, JSON parsing is stable; failures concentrate on argument semantic mismatch, with a smaller number of call-timing and schema issues.
- For DeepSeek stream, parser correctness is stable; anomalies are direct-answer cases that still emit reasoning and a few length-finished responses.
- Next same-task comparisons should run Qwen2.5 on stream and DeepSeek/Qwen tool-call where parser support allows, then rerun failure analysis by model and category.
- Run the new positive-only structured/grammar-guided A/B task to isolate schema-constrained argument generation from tool-selection/no-tool behavior.
