"""Tools: what the agent can do besides writing text.

Each tool has a name, a description (what the model reads to decide when to use it), the argument schema (JSON
Schema) and the Python function that actually runs. The description is part of the harness: changing the text
changes the agent's behavior.

Key rule: a tool never crashes the harness. Any error (missing argument, exception) goes back to the model as text,
so it can fix it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable

from harness.prompts import P


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict                      # JSON Schema of the arguments object
    function: Callable[..., str]          # takes the arguments and returns text for the model

    def to_api(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


def run_call(tools: dict[str, Tool], name: str, arguments: Any) -> str:
    """Runs a call requested by the model and returns the text of the result (or of the error)."""
    if name not in tools:
        return P.TOOL_UNKNOWN.format(name=name, available=", ".join(tools))
    if not isinstance(arguments, dict) or "_format_error" in arguments:
        raw = arguments.get("_format_error") if isinstance(arguments, dict) else arguments
        return P.TOOL_BAD_JSON.format(raw=str(raw)[:200])
    required = tools[name].parameters.get("required", [])
    missing = [p for p in required if p not in arguments]
    if missing:
        return P.TOOL_MISSING_ARGS.format(missing=", ".join(missing))
    try:
        return tools[name].function(**arguments)
    except TypeError as e:
        return P.TOOL_INVALID_ARGS.format(name=name, error=e)
    except Exception as e:                                   # never crashes the harness
        return P.TOOL_RAISED.format(name=name, kind=type(e).__name__, error=e)


def truncate(text: str, limit: int = 2000) -> str:
    """Shortens long output, keeping the beginning and the end (where the command and the error usually are)."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + P.CHARS_OMITTED.format(n=len(text) - limit) + text[-half:]


def to_json(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False)


_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_TMP_PATH = re.compile(r"(/private)?/var/folders/[^\s\"']*/|/tmp/[^\s\"'/]+/")


def clean(text: str, traceback_lines: int = 6) -> str:
    """Stage 4: makes tool output more useful to the model.

    - removes terminal color codes (ANSI);
    - replaces temporary-directory paths with just the file name;
    - in a Python traceback, keeps only the last lines, where the failing line and the message are.
    """
    text = _TMP_PATH.sub("", _ANSI.sub("", text))
    marker = "Traceback (most recent call last):"
    if marker in text:
        before, after = text.split(marker, 1)
        lines = after.strip("\n").splitlines()
        if len(lines) > traceback_lines:
            after = P.TRACEBACK_LINES_OMITTED.format(n=len(lines) - traceback_lines) + \
                    "\n".join(lines[-traceback_lines:])
        else:
            after = "\n" + "\n".join(lines)
        text = before + marker + after
    return text
