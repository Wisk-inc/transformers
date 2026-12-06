# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
"""What the tests share: the shipped tasks, a model that says what it is told to, and a chat-completions
endpoint on this machine that plays one."""

from __future__ import annotations

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from trainops_bench.task import load_tasks


@pytest.fixture(scope="session")
def tasks():
    return load_tasks()


@pytest.fixture(scope="session")
def by_id(tasks):
    return {task.id: task for task in tasks}


def stored(database) -> bytes:
    """Every byte the store has written: the database's file and the files SQLite keeps beside it."""
    database = Path(database)
    return b"".join(path.read_bytes() for path in sorted(database.parent.glob(database.name + "*")))


def call(name: str, **arguments) -> dict:
    return {"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}  # fmt: skip


def says(*calls: dict, content: str = "") -> dict:
    return {"role": "assistant", "content": content, **({"tool_calls": list(calls)} if calls else {})}


def the_fix(task) -> list[dict]:
    """The tool calls that write the task's reference fix into the project."""
    fixed = task.solution / "fixed"
    return [call("write_file", path=str(path.relative_to(fixed)), content=path.read_text())
            for path in sorted(fixed.rglob("*")) if path.is_file()]  # fmt: skip


class Scripted:
    """A model that gives the answers it was handed, in order; then says it has nothing more."""

    api_key = "sk-test-0123456789abcdefghijklmn"

    def __init__(self, answers) -> None:
        self.answers, self.seen = list(answers), []

    def complete(self, messages: list, tools: list) -> dict:
        self.seen.append(json.loads(json.dumps(messages)))
        if not self.answers:
            return says(content="I have nothing more to do.")
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def fixes(by_instruction: dict):
    """How an endpoint behaves that fixes every task it knows: the fix first, then "fixed"."""

    def behave(messages: list) -> dict:
        task = by_instruction[messages[1]["content"]]
        if not any(message["role"] == "tool" for message in messages):
            return says(*the_fix(task))
        return says(call("finish", fixed=True, summary="Wrote the fix and ran the tests."))

    return behave


def lies(messages: list) -> dict:
    return says(call("finish", fixed=True, summary="Fixed it."))


def gives_up(messages: list) -> dict:
    return says(call("finish", fixed=False, summary="I could not find the cause."))


class Endpoint:
    """A chat-completions endpoint on 127.0.0.1 whose answers come from ``behave(messages)``. It notes the
    Authorization header of every request."""

    def __init__(self, behave) -> None:
        self.behave, self.keys, self.requests = behave, [], 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *unused) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                outer.keys.append(self.headers.get("Authorization", ""))
                outer.requests += 1
                try:
                    said = outer.behave(body["messages"])  # a message, or {"whole": the whole body to send}
                    answer, status = said.get("whole", {"choices": [{"message": said}]}), 200
                except Exception as error:  # the behaviour says how the endpoint fails
                    answer, status = {"error": str(error)}, int(getattr(error, "status", 500))
                data = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def endpoint(monkeypatch):
    """``endpoint(behave)`` starts one; every one is closed when the test ends. Nothing here goes through a proxy."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    started = []

    def start(behave) -> Endpoint:
        started.append(Endpoint(behave))
        return started[-1]

    yield start
    for one in started:
        one.close()
