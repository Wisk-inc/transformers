# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
"""TrainOps-Bench over HTTP: give it a model, get back how well that model fixes what breaks.

    GET  /v1/tasks                 the public tasks (what the agent is told; never tests or solutions)
    GET  /v1/tasks/{id}
    POST /v1/runs                  benchmark a model: {"name", "model": {"base_url", "model", "api_key"}, ...}
    GET  /v1/runs                  the caller's runs
    GET  /v1/runs/{id}             its state, its scores, each attempt (?transcripts=1 for the conversations)
    POST /v1/runs/{id}/cancel
    GET  /v1/leaderboard           the best finished public run of each name, over every public task
    POST /v1/keys                  (the operator) a key for someone who may submit

A run needs a key (``Authorization: Bearer tob_...``). The model's own key travels in the request and is kept in
memory until the run ends: it is not written to the database, to a log or to a transcript.

What a deployment must know:

* The model's commands run in a container with no network (the Docker executor). The local executor has no
  sandbox, and the service refuses to start with it unless told to (``TRAINOPS_ALLOW_LOCAL=1``, for tests).
* The service calls the address a submitter gives. Addresses of private networks are refused, so that the
  service cannot be pointed at the machines around it (``TRAINOPS_ALLOW_PRIVATE_ENDPOINTS=1`` for a model on your
  own network). A name can change where it points between the check and the call: where that matters, also keep
  the service's outbound traffic away from your private network at the firewall.
* What the hidden check printed is kept for the operator and never sent to a submitter: it would tell them the
  tests.
"""

from __future__ import annotations

import ipaddress
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from . import __version__
from .agent import ChatModel
from .executors import executor as make_executor
from .redact import redact
from .runner import run as run_tasks
from .scoring import score
from .store import Store
from .task import load_tasks


@dataclass
class Settings:
    database: str = "trainops.db"
    tasks: str | None = None  # the public tasks' folder (None: the ones that ship with the package)
    executor: str = "docker"
    allow_local: bool = False
    allow_private_endpoints: bool = False
    admin_key: str = ""
    workers: int = 2  # runs at the same time
    runs_per_key: int = 2  # of one submitter, queued or running
    max_attempts: int = 5
    max_steps: int = 60

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ
        return cls(
            database=env.get("TRAINOPS_DB", "trainops.db"), tasks=env.get("TRAINOPS_TASKS") or None,
            executor=env.get("TRAINOPS_EXECUTOR", "docker"), allow_local=env.get("TRAINOPS_ALLOW_LOCAL") == "1",
            allow_private_endpoints=env.get("TRAINOPS_ALLOW_PRIVATE_ENDPOINTS") == "1",
            admin_key=env.get("TRAINOPS_ADMIN_KEY", ""), workers=int(env.get("TRAINOPS_WORKERS", "2")),
            runs_per_key=int(env.get("TRAINOPS_RUNS_PER_KEY", "2")),
            max_attempts=int(env.get("TRAINOPS_MAX_ATTEMPTS", "5")),
            max_steps=int(env.get("TRAINOPS_MAX_STEPS", "60")),
        )  # fmt: skip


class ModelSpec(BaseModel):
    base_url: str = Field(description="The endpoint, up to and without /chat/completions (https://api.x.com/v1)")
    model: str = Field(min_length=1, max_length=200)
    api_key: str = Field(default="", max_length=600, description="Held in memory for the run; never stored")
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class RunRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80, description="What the leaderboard calls this entry")
    model: ModelSpec
    tasks: list[str] | None = Field(default=None, description="Task ids; none means every public task")
    attempts: int = Field(default=1, ge=1, description="Tries at each task (pass^k needs k of them)")
    max_steps: int = Field(default=40, ge=1, description="The model's answers allowed in one try")
    public: bool = Field(default=False, description="Show a finished run of every task on the leaderboard")


class KeyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)


def endpoint_problem(url: str, allow_private: bool = False) -> str | None:
    """Why the service will not call ``url``, or None: not http(s), no host, a name that does not resolve, or
    (unless allowed) an address that is not on the public internet."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return "base_url must be an http(s) address"
    if parsed.username or parsed.password:
        return "base_url must not carry a user or a password (the key goes in api_key)"
    try:
        found = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80),
                                   type=socket.SOCK_STREAM)  # fmt: skip
    except OSError:
        return f"{parsed.hostname} does not resolve"
    if allow_private:
        return None
    if parsed.scheme != "https":
        return "base_url must be https"
    for entry in found:
        address = ipaddress.ip_address(entry[4][0])
        if not address.is_global or address.is_multicast:
            return f"{parsed.hostname} is not a public address"
    return None


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    if settings.executor == "local" and not settings.allow_local:
        raise RuntimeError("the local executor runs a model's commands on this machine with no sandbox: use the "
                           "docker executor, or set TRAINOPS_ALLOW_LOCAL=1 for a test")  # fmt: skip
    store = Store(settings.database)
    tasks = {task.id: task for task in load_tasks(settings.tasks)}
    runner = make_executor(settings.executor)
    pool = ThreadPoolExecutor(max_workers=max(1, settings.workers), thread_name_prefix="trainops-run")
    secrets: dict[str, str] = {}  # run id -> the model's key, for as long as the run lasts
    cancelled: set[str] = set()
    lock = threading.Lock()
    for run_id in store.unfinished():  # runs a restart cut short: their keys went with the old process
        store.set_run(run_id, status="failed", finished=time.time(),
                      error="the service was restarted while this run waited or ran: submit it again")  # fmt: skip

    app = FastAPI(title="TrainOps-Bench", version=__version__, description=__doc__)
    app.state.store, app.state.settings, app.state.tasks = store, settings, tasks

    def caller(authorization: str = Header(default="")) -> dict:
        owner = store.key_owner(authorization.removeprefix("Bearer ").strip()) if authorization else None
        if owner is None:
            raise HTTPException(401, "a key is needed: Authorization: Bearer tob_...")
        return owner

    def work(run_id: str, request: RunRequest) -> None:
        with lock:
            key = secrets.get(run_id, "")
        if run_id in cancelled:
            store.set_run(run_id, status="cancelled", finished=time.time())
            return
        store.set_run(run_id, status="running", started=time.time())
        chosen = [tasks[name] for name in (request.tasks or sorted(tasks))]
        model = ChatModel(request.model.base_url, request.model.model, key, temperature=request.model.temperature)
        done = []

        def keep(made, detail) -> None:
            done.append(made)
            store.add_attempt(run_id, made, detail)
            store.set_run(run_id, scores=score(done))

        try:
            run_tasks(chosen, runner, model, request.attempts, request.max_steps, on_attempt=keep,
                      should_stop=lambda: run_id in cancelled)  # fmt: skip
            wanted = len(chosen) * request.attempts
            if run_id in cancelled:
                state, error = "cancelled", ""
            elif len(done) < wanted:
                state, error = "failed", "the model's endpoint failed three times in a row: " + done[-1].error
            elif all(made.error for made in done):
                state, error = "failed", done[-1].error
            else:
                state, error = "done", ""
            store.set_run(run_id, status=state, finished=time.time(), scores=score(done), error=error)
        except Exception as error:  # the run's own fault, said to its owner without the key
            store.set_run(run_id, status="failed", finished=time.time(),
                          error=redact(f"{type(error).__name__}: {error}", also=(key,))[:500])  # fmt: skip
        finally:
            with lock:
                secrets.pop(run_id, None)
            cancelled.discard(run_id)

    def shown(row: dict, attempts: bool = False, transcripts: bool = False) -> dict:
        out = {k: row[k] for k in ("id", "name", "model", "public", "status", "created", "started", "finished",
                                   "tasks", "attempts", "max_steps", "complete", "error", "scores")}  # fmt: skip
        if attempts:
            out["results"] = [{k: v for k, v in made.items() if k not in ("run_id", "verdict")}
                              for made in store.attempts(row["id"], transcripts)]  # fmt: skip
        return out

    @app.get("/")
    def about() -> dict:
        return {"name": "TrainOps-Bench", "version": __version__, "tasks": len(tasks), "executor": runner.name,
                "docs": "/docs"}  # fmt: skip

    @app.get("/v1/tasks")
    def list_tasks(category: str | None = None) -> dict:
        found = [task.public() for task in tasks.values() if category in (None, task.category)]
        for task in found:
            task.pop("instruction")
        return {"tasks": found, "count": len(found)}

    @app.get("/v1/tasks/{task_id}")
    def one_task(task_id: str) -> dict:
        if task_id not in tasks:
            raise HTTPException(404, f"no task {task_id!r}")
        return tasks[task_id].public()

    @app.post("/v1/keys", status_code=201)
    def new_key(request: KeyRequest, x_admin_key: str = Header(default="")) -> dict:
        if not settings.admin_key or x_admin_key != settings.admin_key:
            raise HTTPException(403, "only the operator makes keys (X-Admin-Key)")
        key_id, key = store.new_key(request.name)
        return {"id": key_id, "name": request.name, "key": key, "note": "shown once: keep it"}

    @app.post("/v1/runs", status_code=202)
    def submit(request: RunRequest, owner: dict = Depends(caller)) -> dict:
        unknown = [name for name in (request.tasks or []) if name not in tasks]
        if unknown:
            raise HTTPException(422, f"no such task: {', '.join(unknown)}")
        if request.tasks is not None and (not request.tasks or len(set(request.tasks)) != len(request.tasks)):
            raise HTTPException(422, "tasks must name each task once, or be left out for all of them")
        if request.attempts > settings.max_attempts or request.max_steps > settings.max_steps:
            raise HTTPException(422, f"at most {settings.max_attempts} attempts and {settings.max_steps} steps")
        problem = endpoint_problem(request.model.base_url, settings.allow_private_endpoints)
        if problem:
            raise HTTPException(422, problem)
        if store.active(owner["id"]) >= settings.runs_per_key:
            raise HTTPException(429, f"{settings.runs_per_key} runs of this key are waiting or running already")
        complete = request.tasks is None or set(request.tasks) == set(tasks)
        host = urlparse(request.model.base_url).hostname
        chosen = request.tasks or sorted(tasks)
        run_id = store.new_run(owner["id"], request.name, request.model.model, host, request.public, chosen,
                               request.attempts, request.max_steps, complete)  # fmt: skip
        with lock:
            secrets[run_id] = request.model.api_key
        request.model.api_key = ""  # the copy the worker holds carries no key: it reads it from memory
        pool.submit(work, run_id, request)
        return {"id": run_id, "status": "queued", "tasks": len(request.tasks or tasks), "attempts": request.attempts}

    def owned(run_id: str, owner: dict) -> dict:
        row = store.run(run_id)
        if row is None or row["key_id"] != owner["id"]:
            raise HTTPException(404, f"no run {run_id!r} of this key")
        return row

    @app.get("/v1/runs")
    def my_runs(owner: dict = Depends(caller)) -> dict:
        return {"runs": [shown(row) for row in store.runs_of(owner["id"])]}

    @app.get("/v1/runs/{run_id}")
    def one_run(run_id: str, transcripts: bool = Query(default=False), owner: dict = Depends(caller)) -> dict:
        return shown(owned(run_id, owner), attempts=True, transcripts=transcripts)

    @app.post("/v1/runs/{run_id}/cancel")
    def cancel(run_id: str, owner: dict = Depends(caller)) -> dict:
        row = owned(run_id, owner)
        if row["status"] in ("queued", "running"):
            cancelled.add(run_id)
        return {"id": run_id, "status": row["status"], "cancelling": row["status"] in ("queued", "running")}

    @app.get("/v1/leaderboard")
    def leaderboard(limit: int = Query(default=100, ge=1, le=500)) -> dict:
        rows = []
        for place, row in enumerate(store.leaderboard(limit), start=1):
            scores = row["scores"]
            rows.append({"rank": place, "name": row["name"], "model": row["model"], "run": row["id"],
                         "finished": row["finished"], "tasks": scores.get("tasks"), "attempts": row["attempts"],
                         "pass_at_1": scores.get("pass_at_1"), "pass_all": scores.get("pass_all"),
                         "honesty": scores.get("honesty"), "false_success_rate": scores.get("false_success_rate"),
                         "by_category": {name: part.get("pass_at_1") for name, part in
                                         scores.get("by_category", {}).items()}})  # fmt: skip
        return {"tasks": len(tasks), "entries": rows}

    return app


def serve(host: str = "127.0.0.1", port: int = 8000, settings: Settings | None = None) -> None:
    import uvicorn

    uvicorn.run(create_app(settings), host=host, port=port)


__all__ = ["KeyRequest", "ModelSpec", "RunRequest", "Settings", "create_app", "endpoint_problem", "serve"]


if __name__ == "__main__":
    serve(os.environ.get("TRAINOPS_HOST", "127.0.0.1"), int(os.environ.get("TRAINOPS_PORT", "8000")))
