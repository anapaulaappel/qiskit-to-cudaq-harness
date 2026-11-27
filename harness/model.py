"""Talks to a language model through an OpenAI-compatible API (Ollama, vLLM, MaaS).

One public function, `chat`. It sends the message list and the available tools and returns what the model answered:
text, tool calls, or both.

Configuration through environment variables (or the `ModelConfig` fields):
  HARNESS_BASE_URL     e.g. http://localhost:11434/v1 (Ollama, the default)
  HARNESS_MODEL        e.g. llama3.2:3b
  HARNESS_KEY_VAR      NAME of the environment variable that holds the API key (e.g. MY_API_KEY). The key itself is
                       never written to a file or a log.
"""
from __future__ import annotations

import ast
import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field

from harness.prompts import P


@dataclass
class ModelConfig:
    base_url: str = field(default_factory=lambda: os.environ.get("HARNESS_BASE_URL", "http://localhost:11434/v1"))
    model: str = field(default_factory=lambda: os.environ.get("HARNESS_MODEL", "llama3.2:3b"))
    key_var: str = field(default_factory=lambda: os.environ.get("HARNESS_KEY_VAR", ""))
    temperature: float = 0.0           # deterministic: reproducible results
    # Models that reason before answering spend much of this on reasoning: with 2048, Nemotron Cascade returned an
    # empty answer on almost every turn (25 Nov 2026).
    max_tokens: int = field(default_factory=lambda: int(os.environ.get("HARNESS_MAX_TOKENS", "8192")))
    timeout: int = 300
    retries: int = 3                   # attempts on transient errors (timeout, 429, 5xx)
    # Extra fields for the request body, as JSON (e.g. '{"chat_template_kwargs": {"enable_thinking": false}}').
    extra_body: dict = field(default_factory=lambda: json.loads(os.environ.get("HARNESS_EXTRA_JSON", "{}")))
    # True: do not use the API "tools" field; describe the tools in the prompt and parse the call from the text
    # (for servers without native tool calling, such as vLLM without --tool-call-parser).
    tools_in_prompt: bool = field(default_factory=lambda: os.environ.get("HARNESS_TOOLS_IN_PROMPT") == "1")


@dataclass
class Reply:
    text: str                           # what the model wrote (may be empty if it only called tools)
    calls: list[dict]                   # [{"id", "name", "arguments": dict}]
    raw_message: dict                   # the message as returned by the API, kept in the history
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    recovered_format: bool = False      # True if the call was written in the text and the harness recovered it
    retries: int = 0                    # how many times the request was repeated after a transient error
    finish_reason: str = ""             # API finish_reason: "stop", "tool_calls" or "length" (cut at the limit)
    reasoning_chars: int = 0            # length of the separately returned reasoning (reasoning_content), if any


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


class TransientError(RuntimeError):
    """Infrastructure failure (timeout, overloaded server): not the agent's fault."""


def _post_with_retries(cfg: ModelConfig, body: dict) -> tuple[dict, int]:
    """Repeats the request on transient errors, waiting 5 s, 20 s, ... Returns (response, retries)."""
    for i in range(cfg.retries):
        try:
            return _post(cfg, body), i
        except TransientError:
            if i == cfg.retries - 1:
                raise
            time.sleep(5 * 4 ** i)
    raise AssertionError("unreachable")


def _post(cfg: ModelConfig, body: dict) -> dict:
    headers = {"Content-Type": "application/json"}
    if cfg.key_var:
        key = os.environ.get(cfg.key_var)
        if not key:
            raise RuntimeError(f"environment variable {cfg.key_var} is not set")
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(cfg.base_url.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=cfg.timeout, context=_ssl_context()) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        msg = f"HTTP {e.code} from the model: {e.read()[:300].decode(errors='ignore')}"
        transient = e.code == 429 or e.code >= 500 or (e.code == 403 and "not ready" in msg)
        raise (TransientError if transient else RuntimeError)(msg) from None
    except (TimeoutError, urllib.error.URLError, ConnectionError) as e:
        raise TransientError(f"{type(e).__name__}: {e}") from None


def _native_calls(msg: dict) -> list[dict]:
    """Calls in the official API format (the tool_calls field)."""
    out = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        args = fn.get("arguments") or "{}"
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"_format_error": args}        # the harness returns this to the model as an error
        out.append({"id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}", "name": fn.get("name", ""), "arguments": args})
    return out


_CALL_JSON = re.compile(r'\{\s*"name"\s*:\s*"(?P<name>[\w.-]+)"\s*,\s*"(?:arguments|parameters)"\s*:\s*(?P<args>\{.*\})\s*\}', re.S)


def _calls_in_text(text: str, valid_names: set[str]) -> list[dict]:
    """Small models sometimes write the call as JSON in the text instead of using the official field.
    We recover that case (and flag it, because it says something about the model)."""
    out = []
    for m in _CALL_JSON.finditer(text or ""):
        if m.group("name") not in valid_names:
            continue
        try:
            args = json.loads(m.group("args"))
        except json.JSONDecodeError:
            continue
        out.append({"id": f"call_{uuid.uuid4().hex[:8]}", "name": m.group("name"), "arguments": args})
    return out


def _pythonic_calls(text: str, params: dict[str, list[str]]) -> list[dict]:
    """Some models (e.g. Llama 4) write calls in their own Python-like format inside the text, for example
    `[executar_python(codigo="...")]` or `[executar_python("...")]`, and some servers do not parse it. We recover it
    the same way as the JSON case: keyword arguments by name, positional arguments in the schema's order."""
    out = []
    text = text or ""
    for m in re.finditer(r"\b(" + "|".join(map(re.escape, params)) + r")\s*\(", text) if params else []:
        start = m.start()
        for end in (i + 1 for i, ch in enumerate(text) if ch == ")" and i > m.end() - 2):
            try:
                node = ast.parse(text[start:end], mode="eval").body
            except SyntaxError:
                continue
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
                break
            try:
                args = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords if kw.arg}
                args.update({params[m.group(1)][i]: ast.literal_eval(a) for i, a in enumerate(node.args)
                             if i < len(params[m.group(1)])})
            except (ValueError, SyntaxError):
                break
            out.append({"id": f"call_{uuid.uuid4().hex[:8]}", "name": m.group(1), "arguments": args})
            break
    return out


def _tool_instructions(tools: list[dict]) -> str:
    lines = list(P.TEXT_TOOLS_HEADER)
    for t in tools:
        fn = t["function"]
        lines.append(P.TEXT_TOOLS_ITEM.format(name=fn["name"], description=fn["description"],
                                                       schema=json.dumps(fn["parameters"], ensure_ascii=False)))
    return "\n".join(lines)


def _to_text_mode(messages: list[dict], tools: list[dict]) -> list[dict]:
    """Converts the history for a server without native tool calls: instructions in the system prompt, calls as
    assistant text and results as user messages."""
    out = []
    for m in messages:
        if m["role"] == "system":
            out.append({"role": "system", "content": m["content"] + _tool_instructions(tools)})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            calls = "\n".join(json.dumps({"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])},
                                         ensure_ascii=False) for c in m["tool_calls"])
            out.append({"role": "assistant", "content": (m.get("content") or "").strip() or calls})
        elif m["role"] == "tool":
            out.append({"role": "user", "content": P.TEXT_TOOL_RESULT.format(content=m["content"])})
        else:
            out.append({"role": m["role"], "content": m.get("content") or ""})
    return out


def chat(messages: list[dict], tools: list[dict] | None, cfg: ModelConfig) -> Reply:
    """Sends the conversation to the model and returns the parsed reply.

    tools: list in the API format ({"type": "function", "function": {...}}), or None.
    """
    text_mode = bool(tools) and cfg.tools_in_prompt
    msgs = _to_text_mode(messages, tools) if text_mode else messages
    body = {"model": cfg.model, "messages": msgs, "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens, "stream": False}
    if tools and not text_mode:
        body["tools"] = tools
    body.update(cfg.extra_body)
    t0 = time.monotonic()
    d, retries = _post_with_retries(cfg, body)
    seconds = time.monotonic() - t0
    choice = d["choices"][0]
    msg = choice["message"]
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    text = msg.get("content") or ""
    calls = _native_calls(msg)
    recovered = False
    if not calls and tools:
        names = {t["function"]["name"] for t in tools}
        calls = _calls_in_text(text, names)
        if not calls:
            calls = _pythonic_calls(text, {t["function"]["name"]: list(t["function"]["parameters"].get("properties", {}))
                                           for t in tools})
        recovered = bool(calls)
    usage = d.get("usage") or {}
    raw = {"role": "assistant", "content": text}
    if calls:   # the history keeps calls in the official format, even when recovered from the text
        raw["tool_calls"] = [{"id": c["id"], "type": "function",
                              "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                             for c in calls]
    return Reply(text=text, calls=calls, raw_message=raw,
                 input_tokens=usage.get("prompt_tokens", 0), output_tokens=usage.get("completion_tokens", 0),
                 seconds=seconds, recovered_format=recovered, retries=retries,
                 finish_reason=choice.get("finish_reason") or "", reasoning_chars=len(reasoning))
