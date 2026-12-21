"""Streaming chat client with client-side timing. Works against any OpenAI-compatible server.

Metric names and formulas follow NVIDIA AIPerf v0.15 so results line up with numbers taken on
CUDA hosts with that tool. All durations are seconds on one monotonic clock.

  time_to_first_token         first non-empty chunk (reasoning counts) minus send time
  time_to_first_output_token  first non-empty non-reasoning chunk minus send time
  time_to_second_token        second non-empty chunk minus the first
  request_latency             last non-empty chunk minus send time
  inter_token_latency         (request_latency - time_to_first_token) / (output_sequence_length - 1)

Token counts come from the server `usage` block. A chunk is not a token: speculative decoding
and server buffering deliver several tokens per chunk, so chunk gaps are reported separately.
Reply text never leaves this function unless keep_text is set; records carry its SHA-256.
"""

import hashlib
import http.client
import json
import socket
import time

FAILURES = (
    "untested",
    "unsupported",
    "startup_timeout",
    "out_of_memory",
    "driver_reset",
    "unexpected_fallback",
    "cache_contamination",
    "truncated",
    "answer_check_failed",
    "request_timeout",
    "http_error",
    "connection_error",
    "empty_reply",
    "bad_stream",
)


def chat_payload(messages, max_tokens, sampling, ignore_eos=False, slot=None):
    payload = {
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": sampling["temperature"],
        "seed": sampling["seed"],
        "cache_prompt": False,
        "ignore_eos": ignore_eos,
        "chat_template_kwargs": {"enable_thinking": sampling["thinking"]},
    }
    if slot is not None:
        payload["id_slot"] = slot
    return payload


def _events(response, deadline, clock):
    """Yield (time, object) per SSE data line. The time is taken when the line has arrived."""
    while True:
        if clock() > deadline:
            raise TimeoutError
        line = response.readline()
        if not line:
            return
        stamp = clock()
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        body = line[5:].strip()
        if body == b"[DONE]":
            return
        yield stamp, json.loads(body)


def stream_chat(host, port, payload, timeout=600, scheduled=None, headers=None, keep_text=False, clock=time.perf_counter):
    """Send one request and return a flat record. Never raises for a failed request."""
    record = {
        "ok": False,
        "failure": None,
        "scheduled": scheduled,
        "start": None,
        "end": None,
        "http_status": None,
        "finish_reason": None,
        "chunks": 0,
        "reasoning_chunks": 0,
    }
    marks, first_output, text, usage, timings = [], None, [], None, None
    conn = http.client.HTTPConnection(host, port, timeout=min(timeout, 600))
    try:
        body = json.dumps(payload).encode()
        record["start"] = start = clock()
        deadline = start + timeout
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json", **(headers or {})})
        response = conn.getresponse()
        record["http_status"] = response.status
        if response.status != 200:
            record["failure"] = "http_error"
            return record
        for stamp, event in _events(response, deadline, clock):
            usage = event.get("usage") or usage
            timings = event.get("timings") or timings
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                content = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if content or reasoning:
                    marks.append(stamp)
                    record["reasoning_chunks"] += bool(reasoning and not content)
                if content:
                    first_output = first_output or stamp
                    text.append(content)
                record["finish_reason"] = choice.get("finish_reason") or record["finish_reason"]
    except (TimeoutError, socket.timeout):
        record["failure"] = "request_timeout"
    except (OSError, http.client.HTTPException):
        record["failure"] = "connection_error"
    except (ValueError, AttributeError, TypeError):
        record["failure"] = "bad_stream"
    finally:
        record["end"] = clock()
        conn.close()

    record["chunks"] = len(marks)
    usage = usage or {}
    record["input_sequence_length"] = usage.get("prompt_tokens")
    record["output_sequence_length"] = osl = usage.get("completion_tokens")
    joined = "".join(text)
    record["text_sha256"] = hashlib.sha256(joined.encode("utf8")).hexdigest() if joined else None
    if keep_text:
        record["text"] = joined
    if timings:
        # Engine-side view, kept only as a cross-check of the client-side numbers.
        record["server"] = {
            k: timings.get(k)
            for k in ("prompt_n", "cache_n", "predicted_n", "prompt_per_second", "predicted_per_second", "draft_n", "draft_n_accepted")
        }
    if marks:
        record["time_to_first_token"] = ttft = marks[0] - start
        record["request_latency"] = latency = marks[-1] - start
        record["time_to_first_output_token"] = first_output - start if first_output else None
        record["time_to_second_token"] = marks[1] - marks[0] if len(marks) > 1 else None
        gaps = sorted(b - a for a, b in zip(marks, marks[1:]))
        record["inter_chunk_latency_max"] = gaps[-1] if gaps else None
        record["inter_chunk_latency_median"] = gaps[len(gaps) // 2] if gaps else None
        if isinstance(osl, int) and osl >= 2 and latency > ttft:
            record["inter_token_latency"] = itl = (latency - ttft) / (osl - 1)
            record["output_token_throughput_per_user"] = 1 / itl
        if isinstance(osl, int) and osl > 0:
            record["e2e_output_token_throughput"] = osl / latency
    if record["failure"] is None:
        if not marks or record["finish_reason"] is None:
            record["failure"] = "empty_reply" if not marks else "bad_stream"
        else:
            record["ok"] = True
    return record
