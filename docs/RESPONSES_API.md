# OpenAI Responses API

`seppia serve` exposes an OpenAI-compatible **Responses API** alongside Chat Completions.
It runs on the same engine, KV cache and speculative drafter, so an agent can use either API
interchangeably.

```
POST /v1/responses          create a response
GET  /v1/responses/{id}     read a stored response
```

## Request

```json
{
  "model": "qwen4-35b-a3b",
  "input": "Summarise the attached log",
  "instructions": "You are a careful SRE assistant.",
  "tools": [{"type": "function", "name": "read_file",
             "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                            "required": ["path"]}}],
  "tool_choice": "auto",
  "parallel_tool_calls": true,
  "max_output_tokens": 1200,
  "reasoning": {"effort": "high"},
  "text": {"format": {"type": "json_schema", "name": "summary",
                      "schema": {"type": "object", "properties": {"title": {"type": "string"}}}}},
  "previous_response_id": "resp_...",
  "store": true,
  "truncation": "auto",
  "background": false,
  "metadata": {"session": "s-42"},
  "stream": false
}
```

| Field | Behaviour |
| --- | --- |
| `input` | string or items array (`message`, `function_call`, `function_call_output`) |
| `instructions` | prepended as a system turn |
| `tools` / `tool_choice` | OpenAI tool schema; `auto`, `none`, `required`, `{"type":"function","name":…}` |
| `parallel_tool_calls` | `false` keeps a single tool call in the answer |
| `reasoning.effort` | `xhigh` (default), `high`, `low`, `off` (mapped to the model's effort levels) |
| `text.format = json_schema` | schema is added to the system instruction; the reply is plain JSON |
| `previous_response_id` | continues a stored conversation without resending history |
| `store` | `true` (default) keeps up to 32 responses / 64 MiB, LRU-evicted |
| `truncation: "auto"` | drops the oldest messages when the prompt exceeds the context |
| `background: true` | returns `status: "queued"` immediately; poll `GET /v1/responses/{id}` |
| `metadata` | echoed back on the response |

## Response

```json
{
  "id": "resp_...",
  "object": "response",
  "status": "completed",
  "model": "qwen4-35b-a3b",
  "output": [
    {"id": "rs_...", "type": "reasoning",
     "summary": [{"type": "summary_text", "text": "…"}]},
    {"id": "msg_...", "type": "message", "status": "completed", "role": "assistant",
     "content": [{"type": "output_text", "text": "…", "annotations": []}]},
    {"id": "fc_...", "type": "function_call", "status": "completed",
     "call_id": "call_...", "name": "read_file", "arguments": "{\"path\":\"/var/log/app.log\"}"}
  ],
  "output_text": "…",
  "usage": {
    "input_tokens": 812,
    "output_tokens": 96,
    "total_tokens": 908,
    "input_tokens_details": {"cached_tokens": 768},
    "output_tokens_details": {"reasoning_tokens": 64}
  }
}
```

`status` is `completed`, `incomplete` (with `incomplete_details.reason = "max_output_tokens"`) or
`failed`. `usage.input_tokens_details.cached_tokens` reports how many prompt tokens the engine
reused from its checkpoint cache.

## Streaming

With `"stream": true` the server emits standard Responses events:

```
response.created          response.in_progress
response.output_item.added
response.content_part.added
response.output_text.delta / .done
response.reasoning_summary_text.delta / .done
response.function_call_arguments.delta / .done
response.output_item.done
response.completed | response.failed
```

## Notes

- Reasoning is on by default at the model's maximum effort. Give `max_output_tokens` headroom
  (roughly 800–1200 for short tasks, ~2000 for tables) or set `reasoning.effort` to `low`/`off`.
- `json_schema` is enforced through the prompt, not by constrained decoding: validate the reply
  if the downstream contract is strict.
- Chat Completions stays unchanged; both APIs share the same KV cache, so mixing them in one
  conversation keeps prefix reuse.
## Agent swarms and subagents

The Responses API is the intended interface for orchestrators that spawn several subagents
against one box. Three request fields and two headers control admission:

| Knob | Where | Meaning |
| --- | --- | --- |
| `metadata.priority` | body | Rank `0..3`, strongest source. `3` interactive, `2` normal, `1` subagent, `0` batch. |
| `service_tier` | body | OpenAI-compatible fallback: `priority` → 3, `default`/`auto` → 2, `flex` → 1. |
| `x-seppia-priority` | header | Same ranks for proxies that cannot rewrite the body. |
| `prompt_cache_key` | body | Conversation key for KV affinity, same as OpenAI's field. |
| `x-seppia-session` | header | Conversation key for KV affinity; overrides `prompt_cache_key`. |

`background: true` requests run at rank 1 unless a stronger source says otherwise. Rank does
not change results, only queue order: higher ranks are admitted first, lower ranks age in at
`+1` per 10 s so they never starve, and ranks `<= 1` cannot fill the last
`min(4, max_queue / 2)` queue places — an interactive request still gets in while a subagent
flood drains. When the queue is full the API answers `503` with `Retry-After: 1`; retry the
same body.

Affinity matters for tool loops: with `previous_response_id` the server reuses the stored
conversation key, so every turn of one agent lands on the slot that already holds its KV
prefix and reports `usage.input_tokens_details.cached_tokens` instead of re-prefilling the
history. Without any key the engine still reuses the most recent checkpoint when the prefix
matches, but interleaved conversations of different agents evict each other.
