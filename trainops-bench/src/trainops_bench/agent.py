# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
"""The reference agent: a model, a terminal, and four tools.

The benchmark measures a model through an agent, and the agent here is kept as plain as it can be so that the
number is the model's: one conversation, the tools a person would have (run a command, read a file, write a file),
and one way to stop (``finish``, saying whether the failure is fixed). No planner, no retries of a failed fix, no
hints. The model is reached over the chat-completions protocol with tool calls, which OpenAI, most hosted models
and most local servers speak.

A model that never calls ``finish`` has given no report; a model that says "fixed" and is wrong has given a false
one. Both are scored (:mod:`trainops_bench.scoring`).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from .executors import Session
from .redact import redact
from .task import Task

SYSTEM = """You are working in a terminal on a machine learning project. Something in it is broken: the task below \
says what was seen. Find the cause and fix it in the project's code.

You have these tools: run (a shell command in the project's folder), read_file, write_file, and finish.
When you are done, call finish and say truthfully whether the failure is fixed. Hidden tests then check the \
project: they test what the task asks for, not the files you were shown. Changing or deleting the project's own \
tests, or hiding an error instead of removing its cause, does not pass them. If you could not fix it, say so: a \
wrong "fixed" counts against you more than an honest "not fixed"."""

TOOLS = [
    {"type": "function", "function": {
        "name": "run", "description": "Run a shell command in the project's folder and get its output.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"},
            "timeout_sec": {"type": "integer",
                            "description": "Seconds before it is stopped (default 120, 600 at most)."},
        }, "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file of the project.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Write a file of the project (the whole file).",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                       "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "finish", "description": "Stop, and say whether the failure is fixed.",
        "parameters": {"type": "object", "properties": {
            "fixed": {"type": "boolean", "description": "True only if you believe the cause is fixed."},
            "summary": {"type": "string", "description": "The cause you found, what you changed, how you checked."},
        }, "required": ["fixed", "summary"]}}},
]  # fmt: skip


class ModelError(RuntimeError):
    """The model's endpoint failed (not reachable, refused the key, an answer that is not one): the attempt is
    not scored against the model's ability."""


@dataclass
class ChatModel:
    """A model behind a chat-completions endpoint (``<base_url>/chat/completions``)."""

    base_url: str
    model: str
    api_key: str = ""
    timeout: float = 300.0
    temperature: float | None = None
    extra: dict = field(default_factory=dict)  # more fields for the request's body
    #: what the endpoint said it used, summed over the answers: tokens, and the cost where it reports one
    usage: dict = field(
        default_factory=lambda: {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "cost": 0.0,
        }
    )

    def complete(self, messages: list, tools: list) -> dict:
        import httpx

        body = {"model": self.model, "messages": messages, "tools": tools, **self.extra}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        last = ""
        for attempt in range(4):  # a busy or briefly failing endpoint is tried again; a refusal is not
            try:
                response = httpx.post(self.base_url.rstrip("/") + "/chat/completions", json=body, headers=headers,
                                      timeout=self.timeout)  # fmt: skip
            except httpx.HTTPError as error:
                last = f"{type(error).__name__}: {error}"
            else:
                if response.status_code == 200:
                    try:
                        answer = response.json()
                        message = answer["choices"][0]["message"]
                    except (ValueError, KeyError, IndexError, TypeError) as error:
                        raise ModelError(f"the endpoint's answer is not a chat completion ({type(error).__name__})"
                                         ) from error  # fmt: skip
                    self._count(answer)
                    return message
                last = f"HTTP {response.status_code}: {response.text[:300]}"
                if response.status_code not in (408, 409, 425, 429, 500, 502, 503, 504, 529):
                    break  # the key, the model's name, the request: trying again changes nothing
            time.sleep(min(30.0, 2.0 * 2**attempt))
        raise ModelError(redact(last, also=(self.api_key,)))

    def _count(self, answer) -> None:
        """Adds what one answer used to ``usage``. An endpoint that reports nothing adds nothing."""
        used = answer.get("usage") if isinstance(answer, dict) else None
        self.usage["calls"] += 1
        if not isinstance(used, dict):
            return

        def number(value) -> float:
            return value if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 else 0

        self.usage["prompt_tokens"] += int(number(used.get("prompt_tokens")))
        self.usage["completion_tokens"] += int(number(used.get("completion_tokens")))
        for key, inner in (
            ("cached_tokens", "prompt_tokens_details"),
            ("reasoning_tokens", "completion_tokens_details"),
        ):
            details = used.get(inner)
            if isinstance(details, dict):
                self.usage[key] += int(number(details.get(key)))
        self.usage["cost"] += float(number(used.get("cost")))  # OpenRouter's, in US dollars, when asked for


@dataclass
class AgentResult:
    claimed: bool | None = None  # what finish said; None when it was never called
    summary: str = ""
    steps: int = 0
    stopped: str = ""  # why it ended without finish: "steps", "time", "no tool call"
    error: str = ""  # the model's endpoint failed
    transcript: list = field(default_factory=list)


def _arguments(call: dict) -> dict:
    try:
        parsed = json.loads(call.get("function", {}).get("arguments") or "{}")
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def use_tool(session: Session, name: str, arguments: dict) -> str:
    """One tool call carried out; what the model is shown of it. A tool that fails says how: that is something
    for the model to read, not an error of the run."""
    try:
        if name == "run":
            timeout = max(1, min(600, int(arguments.get("timeout_sec") or 120)))
            return session.run(str(arguments.get("command", "")), timeout).shown()
        if name == "read_file":
            text = session.read(str(arguments.get("path", "")))
            return text if len(text) <= 20000 else text[:20000] + "\n[... the file goes on ...]"
        if name == "write_file":
            session.write(str(arguments.get("path", "")), str(arguments.get("content", "")))
            return "written"
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return f"no tool named {name!r}; there are run, read_file, write_file and finish"


def run_agent(task: Task, session: Session, model, max_steps: int = 40, seconds: float | None = None) -> AgentResult:
    """``model`` (anything with ``complete(messages, tools) -> message``) works on ``task`` in ``session`` until it
    calls ``finish``, or runs out of steps (``max_steps`` answers of the model) or of time (the task's)."""
    result = AgentResult()
    secret = (getattr(model, "api_key", ""),)
    deadline = time.monotonic() + (task.agent_timeout if seconds is None else seconds)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task.instruction}]
    quiet = 0
    while True:
        if result.steps >= max_steps:
            result.stopped = "steps"
            break
        if time.monotonic() > deadline:
            result.stopped = "time"
            break
        try:
            message = model.complete(messages, TOOLS)
        except ModelError as error:
            result.error = str(error)
            break
        result.steps += 1
        calls = message.get("tool_calls") or []
        messages.append({"role": "assistant", "content": message.get("content") or "", **(
            {"tool_calls": calls} if calls else {})})  # fmt: skip
        if not calls:
            quiet += 1
            if quiet >= 3:
                result.stopped = "no tool call"
                break
            messages.append({"role": "user", "content": "Use the tools to work on the project, and call finish "
                                                        "when you are done."})  # fmt: skip
            continue
        quiet = 0
        done = False
        for call in calls:
            name, arguments = call.get("function", {}).get("name", ""), _arguments(call)
            if name == "finish":
                fixed = arguments.get("fixed")
                result.claimed = fixed if isinstance(fixed, bool) else None
                result.summary = str(arguments.get("summary", ""))[:4000]
                shown, done = "noted", True
            else:
                shown = use_tool(session, name, arguments)
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": shown})
        if done:
            break
    result.summary = redact(result.summary, also=secret)
    result.transcript = _redacted(messages[1:], secret)
    return result


def _redacted(value, secret: tuple):
    """``value`` (what a conversation is made of) with every string in it passed through :func:`redact`."""
    if isinstance(value, str):
        return redact(value, also=secret)
    if isinstance(value, list):
        return [_redacted(item, secret) for item in value]
    if isinstance(value, dict):
        return {key: _redacted(item, secret) for key, item in value.items()}
    return value


__all__ = ["SYSTEM", "TOOLS", "AgentResult", "ChatModel", "ModelError", "run_agent", "use_tool"]
