"""Request model usage, explicitly separating provider values and estimates."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from pcb_rag.context_budget import estimate_tokens
from pcb_rag.rerank_control import extract_usage
from pcb_rag.runtime import DeadlineExceeded, current_control, run_stage

_write_lock = threading.Lock()


class UsageBudgetExceeded(RuntimeError):
    pass


def request_limits(llm):
    metadata = getattr(llm, "metadata", None)
    window = int(getattr(metadata, "context_window", 0) or os.getenv("LLM_CONTEXT_WINDOW", "16384"))
    window = min(window, int(os.getenv("RAG_REQUEST_MAX_TOKENS", str(window))))
    reported = int(getattr(metadata, "num_output", 0) or getattr(llm, "max_tokens", 0) or 0)
    options = getattr(llm, "additional_kwargs", None) or {}
    output = (
        reported if reported > 0 else int(options.get("num_predict") or os.getenv("RAG_OUTPUT_RESERVE_TOKENS", "1024"))
    )
    reserve = max(output, int(os.getenv("RAG_OUTPUT_RESERVE_TOKENS", "1024")))
    envelope = int(os.getenv("RAG_MESSAGE_OVERHEAD_TOKENS", "128")) + estimate_tokens(
        str(getattr(llm, "system_prompt", "") or "")
    )
    tokenizer = getattr(llm, "tokenizer", None)
    count = (lambda value: len(tokenizer(value))) if callable(tokenizer) else estimate_tokens
    return window, output, reserve + envelope, count


def _call_options(llm, prompt, kwargs):
    window, output, reserve, count = request_limits(llm)
    if count(prompt) + reserve > window:
        raise ValueError("serialized model request exceeds its configured window")
    kwargs = dict(kwargs)
    if "openai" in type(llm).__module__:
        kwargs["max_tokens"] = min(int(kwargs.get("max_tokens") or output), output)
        control = current_control()
        if control and "timeout" not in kwargs:
            remaining = control.remaining()
            configured = getattr(llm, "timeout", None)
            kwargs["timeout"] = min(float(configured), remaining) if configured else remaining
    return kwargs


def _write_event(ticket, phase):
    ledger = os.getenv("RAG_USAGE_LEDGER", "")
    if ledger:
        path = Path(ledger)
        path.parent.mkdir(parents=True, exist_ok=True)
        with _write_lock, path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(ticket, phase=phase), ensure_ascii=False) + "\n")


def reserve_usage(stage, texts, model=""):
    control = current_control()
    estimated = sum(estimate_tokens(text) for text in texts)
    ticket = {
        "id": uuid.uuid4().hex,
        "stage": stage,
        "model": model,
        "input_estimated_tokens": estimated,
        "actual_tokens": None,
        "usage_kind": "estimated",
        "status": "reserved",
        "timestamp": time.time(),
    }
    if control:
        control.remaining()
        with control.usage_lock:
            limit = int(os.getenv("RAG_" + stage.upper() + "_MAX_INPUT_TOKENS", "0"))
            used = sum(row["input_estimated_tokens"] for row in control.usage if row["stage"] == stage)
            calls = int(os.getenv("RAG_MAX_MODEL_CALLS", "0"))
            if (limit and used + estimated > limit) or (calls and len(control.usage) >= calls):
                raise UsageBudgetExceeded("configured model usage budget exhausted")
            control.usage.append(ticket)
    _write_event(ticket, "reserved")
    return ticket


def _extract_cached_tokens(raw: Any) -> int | None:
    """从各主流供应商（OpenAI/DeepSeek/Qwen/Anthropic/Gemini）usage 中提取 Prefix Cache 命中 token 数。"""
    if not isinstance(raw, dict):
        return None
    usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else raw
    if not isinstance(usage, dict):
        return None
    for key in ("prompt_cache_hit_tokens", "cache_read_input_tokens", "cached_content_token_count"):
        val = usage.get(key)
        if isinstance(val, int) and val >= 0:
            return val
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
    if isinstance(details, dict):
        val = details.get("cached_tokens")
        if isinstance(val, int) and val >= 0:
            return val
    return None


def finish_usage(ticket, response=None, *, error=False):
    raw = getattr(response, "raw", None) or response
    if hasattr(raw, "model_dump"):
        raw = raw.model_dump()
    if isinstance(raw, dict):
        tokens, source, usage = extract_usage(raw)
        cached = _extract_cached_tokens(raw)
    else:
        tokens, source, usage = None, "unavailable", {}
        cached = None
    ticket.update(
        actual_tokens=tokens,
        cached_tokens=cached,
        usage_kind="actual" if tokens is not None else "estimated",
        usage_source=source,
        usage=usage,
        status="failed" if error else "complete",
    )
    _write_event(ticket, "finished")
    return ticket


def model_complete(llm, prompt, *, system_prompt: str = "", user_prompt: str = "", **kwargs):
    kwargs = _call_options(llm, prompt, kwargs)
    ticket = reserve_usage("llm", [prompt], str(getattr(llm, "model", "")))
    use_cache_split = (
        bool(system_prompt)
        and bool(user_prompt)
        and os.getenv("PROMPT_CACHE_SPLIT", "0").strip().lower() not in {"", "0", "false", "no", "off"}
        and callable(getattr(llm, "chat", None))
    )

    def invoke():
        ticket["status"] = "in_flight"
        try:
            if use_cache_split:
                from llama_index.core.llms import ChatMessage, MessageRole

                messages = [
                    ChatMessage(role=MessageRole.SYSTEM, content=system_prompt),
                    ChatMessage(role=MessageRole.USER, content=user_prompt),
                ]
                chat_resp = llm.chat(messages, **kwargs)
                msg = getattr(chat_resp, "message", None)
                text = getattr(msg, "content", None) if msg is not None else None
                if text is not None and not hasattr(chat_resp, "text"):
                    chat_resp.text = text
                response = chat_resp
            else:
                response = llm.complete(prompt, **kwargs)
        except BaseException:
            finish_usage(ticket, error=True)
            raise
        finish_usage(ticket, response)
        return response

    try:
        return run_stage("llm", invoke)
    except DeadlineExceeded:
        # The worker may still receive a billable provider response. Its final
        # event reconciles this reservation instead of claiming zero usage.
        if ticket["status"] in {"reserved", "in_flight"}:
            ticket["status"] = "cancelled_before_send" if ticket["status"] == "reserved" else "cancelled_in_flight"
            _write_event(ticket, "cancelled")
        raise


def model_stream(llm, prompt):
    kwargs = _call_options(llm, prompt, {})
    ticket = reserve_usage("llm", [prompt], str(getattr(llm, "model", "")))
    stream = None
    last = None
    sentinel = object()
    try:
        stream = run_stage("llm_stream_open", llm.stream_complete, prompt, **kwargs)
        while True:
            chunk = run_stage("llm_stream", next, stream, sentinel)
            if chunk is sentinel:
                break
            last = chunk
            yield chunk
    except BaseException:
        finish_usage(ticket, last, error=True)
        raise
    finally:
        if stream is not None and hasattr(stream, "close"):
            try:
                stream.close()
            except (RuntimeError, ValueError):
                pass
    finish_usage(ticket, last)
