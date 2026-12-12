# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
"""The command line.

    trainops-bench list                         the tasks
    trainops-bench verify [task ...]            the four gates on each task (oracle, nop, cheat, flake)
    trainops-bench run --base-url URL --model NAME [--api-key-env VAR] [--attempts 3]
                                                benchmark a model from this machine
    trainops-bench serve [--host H] [--port P]  the HTTP service (settings in TRAINOPS_* variables)
    trainops-bench key NAME                     (the operator) a key for someone who may submit runs

A model's key is read from an environment variable you name, never from the command line (where it would stay in
the shell's history and in the list of processes)."""

from __future__ import annotations

import argparse
import json
import os
import sys

from .executors import executor as make_executor
from .gates import check
from .scoring import score
from .task import load_tasks


def _executor(name: str):
    runner = make_executor(name)
    if name == "docker" and not runner.available():
        raise SystemExit("docker does not answer here (docker info). Start it, or use --executor local for tasks "
                         "and agents you trust: it runs their commands on this machine with no sandbox")  # fmt: skip
    return runner


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trainops-bench", description=__doc__.split("\n")[0])
    parser.add_argument("--tasks-dir", default=None, help="a folder of tasks (default: the ones that ship)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="the tasks")
    verify = commands.add_parser("verify", help="the four gates on each task")
    verify.add_argument("task", nargs="*")
    verify.add_argument("--executor", default="docker", choices=["docker", "local"])
    verify.add_argument("--runs", type=int, default=3, help="times the oracle and the nop are run (the flake gate)")
    run = commands.add_parser("run", help="benchmark a model from this machine")
    run.add_argument("--base-url", required=True, help="the endpoint, without /chat/completions")
    run.add_argument("--model", required=True)
    run.add_argument("--api-key-env", default="", help="the NAME of the environment variable that holds the key")
    run.add_argument("--task", action="append", default=[], help="a task id (repeat; default: all)")
    run.add_argument("--attempts", type=int, default=1)
    run.add_argument("--max-steps", type=int, default=40)
    run.add_argument("--executor", default="docker", choices=["docker", "local"])
    run.add_argument("--out", default="", help="write the scores and every attempt to this JSON file")
    run.add_argument(
        "--extra", default="{}", help='more fields for each request, as JSON (e.g. \'{"usage": {"include": true}}\')'
    )
    run.add_argument("--transcripts", action="store_true", help="keep each attempt's conversation in --out")
    run.add_argument(
        "--max-cost",
        type=float,
        default=0.0,
        help="stop before the next attempt once the endpoint has reported this many US dollars",
    )
    serve = commands.add_parser("serve", help="the HTTP service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    key = commands.add_parser("key", help="a key for someone who may submit runs")
    key.add_argument("name")
    key.add_argument("--database", default=os.environ.get("TRAINOPS_DB", "trainops.db"))
    args = parser.parse_args(argv)

    if args.command == "list":
        for task in load_tasks(args.tasks_dir):
            print(f"{task.id:38} {task.category:22} {task.difficulty:7} {task.title}")
        return 0
    if args.command == "verify":
        tasks, runner, failed = load_tasks(args.tasks_dir, args.task or None), _executor(args.executor), 0
        for task in tasks:
            report = check(task, runner, args.runs)
            print(report.said(), flush=True)
            failed += not report.ok
        print(f"{len(tasks) - failed} of {len(tasks)} tasks passed every gate")
        return 1 if failed else 0
    if args.command == "run":
        from .agent import ChatModel
        from .runner import run as run_tasks

        api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
        if args.api_key_env and not api_key:
            raise SystemExit(f"the environment variable {args.api_key_env} is empty")
        tasks = load_tasks(args.tasks_dir, args.task or None)
        details = []
        try:
            extra = json.loads(args.extra)
            assert isinstance(extra, dict)
        except (ValueError, AssertionError):
            raise SystemExit("--extra must be a JSON object") from None
        model = ChatModel(args.base_url, args.model, api_key, extra=extra)

        def said(made, detail) -> None:
            kept = {"transcript": detail["transcript"]} if args.transcripts else {}
            details.append({**made.row(), "summary": detail["summary"], "stopped": detail["stopped"], **kept})
            print(f"{made.task} (try {made.attempt}): {made.error or made.outcome}, {made.steps} steps, "
                  f"{made.seconds:.0f} s", flush=True)  # fmt: skip

        def spent() -> bool:
            return bool(args.max_cost) and model.usage["cost"] >= args.max_cost

        done = run_tasks(tasks, _executor(args.executor), model, args.attempts, args.max_steps, on_attempt=said,
                         should_stop=spent)  # fmt: skip
        scores = score(done)
        planned = len(tasks) * args.attempts
        print(json.dumps({k: v for k, v in scores.items() if k not in ("by_task",)}, indent=1))
        print(f"usage: {json.dumps(model.usage)}" + (f"; stopped at the cost limit after {len(done)} of {planned} "
              "attempts" if len(done) < planned and spent() else ""))  # fmt: skip
        if args.out:
            with open(args.out, "w") as handle:
                json.dump({"model": args.model, "base_url": args.base_url, "attempts_planned": planned,
                           "max_steps": args.max_steps, "executor": args.executor, "extra": extra,
                           "usage": model.usage, "scores": scores, "attempts": details}, handle, indent=1)  # fmt: skip
        return 0
    if args.command == "serve":
        from .api import serve as serve_api

        serve_api(args.host, args.port)
        return 0
    if args.command == "key":
        from .store import Store

        key_id, made = Store(args.database).new_key(args.name)
        print(f"key {key_id} for {args.name}: {made}\n(shown once: only its hash is kept)")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
