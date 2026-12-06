# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
"""One model through the tasks: for each task and each attempt a fresh environment, the agent at work in it, then
the hidden tests. What comes back is what :func:`trainops_bench.scoring.score` reads."""

from __future__ import annotations

import time

from .agent import run_agent
from .executors import ExecutorError
from .scoring import Attempt
from .task import Task


def attempt(task: Task, executor, model, number: int = 1, max_steps: int = 40) -> tuple[Attempt, dict]:
    """One try of ``model`` at ``task``: ``(the attempt, what goes with it)``: the agent's summary, why it stopped
    if it never finished, the end of what the hidden check printed, and the conversation."""
    began = time.monotonic()
    detail: dict = {"summary": "", "stopped": "", "check": "", "transcript": []}
    try:
        with executor.start(task) as session:
            result = run_agent(task, session, model, max_steps)
            detail.update(summary=result.summary, stopped=result.stopped, transcript=result.transcript)
            if result.error:  # the model could not be reached: nothing to score
                return Attempt(task.id, number, 0.0, None, task.category, result.steps,
                               time.monotonic() - began, error=f"model: {result.error}"), detail  # fmt: skip
            reward, said = session.verify()
            detail["check"] = said[-2000:]
    except ExecutorError as error:
        return Attempt(task.id, number, 0.0, None, task.category, 0, time.monotonic() - began,
                       error=f"environment: {error}"), detail  # fmt: skip
    return Attempt(task.id, number, reward, result.claimed, task.category, result.steps,
                   time.monotonic() - began), detail  # fmt: skip


def run(tasks: list[Task], executor, model, attempts: int = 1, max_steps: int = 40, on_attempt=None,
        should_stop=None) -> list[Attempt]:  # fmt: skip
    """Every task ``attempts`` times. ``on_attempt(attempt, detail)`` is called as each ends; ``should_stop()``
    True ends the run before the next one. Three attempts in a row that the model's endpoint failed end it too:
    the rest would fail the same way, at the owner's cost."""
    done, model_failures = [], 0
    for number in range(1, attempts + 1):
        for task in tasks:
            if should_stop is not None and should_stop():
                return done
            made, detail = attempt(task, executor, model, number, max_steps)
            done.append(made)
            if on_attempt is not None:
                on_attempt(made, detail)
            model_failures = model_failures + 1 if made.error.startswith("model:") else 0
            if model_failures >= 3:
                return done
    return done


__all__ = ["attempt", "run"]
