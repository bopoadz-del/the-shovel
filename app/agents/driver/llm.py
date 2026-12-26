"""One model call for a driver turn: the active provider, the turn's tools,
``tool_choice`` auto. No tool is forced and no message is rewritten."""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

#: The finish reason of a completion whose provider never said why it ended.
from app.agents.core.computed_answer import UNREPORTED_FINISH as UNREPORTED

# A call that offers tools is a decision: which hat, tool or workflow comes
# next. The same question must choose the same way every time, so decision
# calls are not sampled. A call with no tools only writes prose and keeps the
# agent's own temperature.
DECISION_TEMPERATURE = 0.0
DECISION_SEED = 7

#: How hard DeepSeek reasons before it replies (``reasoning_effort``), set for
#: the driver by ``DRIVER_REASONING``. Unset, the request says nothing of it.
REASONING_LEVELS = ("none", "low", "high", "max")

_LOG = logging.getLogger(__name__)
#: How much of the provider's own reason for a refusal is logged.
_REASON_CHARS = 200


def _unstrict(tool: Dict[str, Any]) -> Dict[str, Any]:
    """``tool`` without the function's ``strict`` flag, for a provider that
    does not declare strict tool schemas (``supports_strict_tools``). The
    schema itself is unchanged and the tool still validates its arguments."""
    fn = tool.get("function")
    if not isinstance(fn, dict) or "strict" not in fn:
        return tool
    return {**tool, "function": {k: v for k, v in fn.items() if k != "strict"}}


def _reasoning(cfg: Dict[str, Any]) -> str:
    """The reasoning effort to ask for, "" to ask for none in particular:
    only DeepSeek takes the field, and only one of its own words is sent."""
    level = (os.getenv("DRIVER_REASONING") or "").strip().lower()
    return level if cfg.get("provider") == "deepseek" and level in REASONING_LEVELS else ""


def _payload(cfg: Dict[str, Any], agent: Any, messages: List[Dict[str, Any]],
             tools: Optional[List[Dict[str, Any]]], model: str, stream: bool) -> Dict[str, Any]:
    from app.agents.runtime import (
        _provider_max_tokens, _provider_temperature, _resolve_attempt_model,
        _sanitize_messages_for_provider,
    )

    effort = _reasoning(cfg)
    payload: Dict[str, Any] = {
        "model": model or _resolve_attempt_model(cfg, agent.model),
        "messages": _sanitize_messages_for_provider(messages, cfg.get("sent_back", ())),
        "temperature": _provider_temperature(cfg, DECISION_TEMPERATURE if tools else agent.temperature),
        "max_tokens": _provider_max_tokens(cfg, agent.max_tokens, effort),
        "stream": stream,
    }
    if effort:
        payload["reasoning_effort"] = effort
    if tools:
        payload["tools"] = tools if cfg.get("supports_strict_tools") else [_unstrict(t) for t in tools]
        payload["tool_choice"] = "auto"
        if cfg.get("supports_seed"):
            payload["seed"] = DECISION_SEED
    return payload


def _refusal(status: int, body: str, payload: Dict[str, Any]) -> str:
    """The error for a request the provider refused, with its own reason, and
    a log line with that reason and how large the request was. The chat door
    shows the user one plain sentence in its place (``user_safe_error``)."""
    reason = str(body or "")[:_REASON_CHARS]
    messages = payload.get("messages") or []
    _LOG.warning("driver: the provider refused a request: HTTP %s, %d messages, %d characters: %s",
                 status, len(messages), sum(len(str(m.get("content") or "")) for m in messages), reason)
    if not status:
        return "The language model could not be reached."
    return f"The language model answered HTTP {status}" + (f": {reason}" if reason else ".")


async def call(agent: Any, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]],
               model: str = "", timeout: float = 120.0) -> Dict[str, Any]:
    """``{"status": "success", "message": {...}}`` or ``{"status": "error", "error": ...}``."""
    import httpx

    from app.agents.runtime import _llm_config
    from app.core import llm_client

    cfg = _llm_config()
    key = os.getenv(cfg["env_key"]) or ""
    if not key:
        return {"status": "error", "error": "The language model is not configured."}
    payload = _payload(cfg, agent, messages, tools, model, stream=False)
    try:
        # The single non-streaming provider egress (records usage on 200).
        resp, data = await llm_client.provider_post(
            cfg["url"], payload, {"Authorization": f"Bearer {key}"},
            timeout=timeout, provider=cfg.get("provider", ""),
            model=payload.get("model", ""), agent_name=getattr(agent, "name", "driver"),
        )
        if resp.status_code != 200 or not data:
            return {"status": "error", "error": _refusal(resp.status_code, resp.text, payload)}
        choice = (data.get("choices") or [{}])[0]
        out: Dict[str, Any] = {"status": "success", "message": choice.get("message") or {}}
        if choice.get("finish_reason"):  # a whole response: reported only when the provider says
            out["finish_reason"] = str(choice["finish_reason"])
        return out
    except httpx.HTTPError as exc:
        return {"status": "error", "error": f"The language model could not be reached ({type(exc).__name__})."}


async def stream(agent: Any, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]],
                 model: str = "", timeout: float = 120.0):
    """The same call, streamed. Yields ``("content", text)`` as the model
    writes, then exactly one ``("done", result)`` with the call's whole
    message (content and any tool calls) -- or ``("done", {"status":
    "error", ...})``."""
    import json

    import contextlib

    from app.agents.runtime import _llm_config
    from app.core import llm_client

    cfg = _llm_config()
    key = os.getenv(cfg["env_key"]) or ""
    if not key:
        yield "done", {"status": "error", "error": "The language model is not configured."}
        return
    payload = _payload(cfg, agent, messages, tools, model, stream=True)
    payload.setdefault("stream_options", {"include_usage": True})
    content: List[str] = []
    reasoning: List[str] = []  # never shown: sent back with the message's tool calls
    calls: Dict[int, Dict[str, Any]] = {}
    finish = ""  # why the provider says the completion ended, as it says it
    try:
        # The single streaming provider egress (records usage at the egress);
        # aclosing closes it deterministically when we stop consuming.
        async with contextlib.aclosing(llm_client.provider_stream(
            cfg["url"], payload, {"Authorization": f"Bearer {key}"},
            timeout=timeout, provider=cfg.get("provider", ""),
            model=payload.get("model", ""), agent_name=getattr(agent, "name", "driver"),
        )) as _stream:
            async for line in _stream:
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                first = (chunk.get("choices") or [{}])[0]
                finish = str(first.get("finish_reason") or finish)
                delta = first.get("delta") or {}
                reasoning.append(str(delta.get("reasoning_content") or ""))
                text = delta.get("content")
                if text:
                    content.append(text)
                    yield "content", text
                for tc in delta.get("tool_calls") or []:
                    slot = calls.setdefault(int(tc.get("index") or 0),
                                            {"id": None, "type": "function",
                                             "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    slot["function"]["name"] += fn.get("name") or ""
                    slot["function"]["arguments"] += fn.get("arguments") or ""
    except llm_client.ProviderStreamError as exc:
        yield "done", {"status": "error", "error": _refusal(exc.status, exc.text, payload)}
        return
    message: Dict[str, Any] = {"content": "".join(content)}
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
        message["reasoning_content"] = "".join(reasoning)
    # A stream that ended without the provider saying why is reported as
    # such; computed_answer.not_the_answer reads it as normal unless empty.
    yield "done", {"status": "success", "message": message, "finish_reason": finish or UNREPORTED}
