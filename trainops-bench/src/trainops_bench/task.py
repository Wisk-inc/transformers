# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
"""A task, as it lies on disk. The layout is Harbor's (docs.harborframework.com/tasks), so a task of this
benchmark runs under Harbor unchanged, and under this package's own runners:

    <task>/task.toml             who made it, what kind it is, the time and the room it gets
    <task>/instruction.md        what the agent is told, and nothing else
    <task>/environment/Dockerfile, environment/workspace/...   the project with the failure in it
    <task>/tests/test.sh         the hidden check: it writes 1 or 0 to /logs/verifier/reward.txt
    <task>/solution/solve.sh     the reference fix (the oracle)
    <task>/solution/cheats/*.sh  ways to make the visible symptom go away without fixing the cause

The agent sees the instruction and the environment. ``tests/`` and ``solution/`` reach its machine only after it
has stopped (the tests), or never (the solution). The cheats are this benchmark's addition: Harbor ignores them,
and :mod:`trainops_bench.gates` runs each one and requires that the hidden check turns it down.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .canary import CANARY

#: where the tasks that ship with the package are (the repository's ``tasks/`` in a checkout)
PACKAGED = Path(__file__).resolve().parent / "tasks"
CHECKOUT = Path(__file__).resolve().parents[2] / "tasks"

CATEGORIES = (
    "numerics", "training-dynamics", "checkpoints", "data", "evaluation", "serving", "agent-infrastructure",
    "fix-without-breaking", "verify-dont-trust",
)  # fmt: skip
DIFFICULTIES = ("easy", "medium", "hard")
#: files of a task that are text and must carry the canary
TEXT_SUFFIXES = (".py", ".sh", ".toml", ".md", ".txt", ".json", ".yaml", ".yml", ".cfg", ".ini", ".log", "")


@dataclass(frozen=True)
class Task:
    path: Path
    id: str
    name: str
    title: str
    category: str
    difficulty: str
    source: str
    instruction: str
    agent_timeout: float = 900.0
    verifier_timeout: float = 300.0
    build_timeout: float = 900.0
    workdir: str = "/app"
    cpus: float = 2.0
    memory_mb: int = 4096
    keywords: tuple = ()
    cheats: tuple = field(default_factory=tuple)

    @property
    def environment(self) -> Path:
        return self.path / "environment"

    @property
    def workspace(self) -> Path:
        return self.environment / "workspace"

    @property
    def tests(self) -> Path:
        return self.path / "tests"

    @property
    def solution(self) -> Path:
        return self.path / "solution"

    def public(self) -> dict:
        """What anyone may know of the task: never its tests, its solution or its cheats."""
        return {"id": self.id, "name": self.name, "title": self.title, "category": self.category,
                "difficulty": self.difficulty, "source": self.source, "keywords": list(self.keywords),
                "agent_timeout_sec": self.agent_timeout, "instruction": self.instruction}  # fmt: skip


def _instruction(text: str) -> str:
    """The instruction as the agent reads it: without the comments (the canary is in one)."""
    return re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL).strip() + "\n"


def load_task(path: str | Path) -> Task:
    """The task in ``path``. Raises :class:`ValueError` naming what is wrong with it."""
    path = Path(path).resolve()
    wrong = [name for name in ("task.toml", "instruction.md", "environment/Dockerfile", "tests/test.sh",
                               "solution/solve.sh") if not (path / name).is_file()]  # fmt: skip
    if wrong:
        raise ValueError(f"{path.name}: not a task (missing {', '.join(wrong)})")
    try:
        config = tomllib.loads((path / "task.toml").read_text())
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"{path.name}: task.toml does not read ({error})") from error
    meta, about = config.get("metadata", {}), config.get("task", {})
    environment = config.get("environment", {})
    task = Task(
        path=path,
        id=path.name,
        name=str(about.get("name") or f"trainops/{path.name}"),
        title=str(meta.get("title", path.name)),
        category=str(meta.get("category", "")),
        difficulty=str(meta.get("difficulty", "")),
        source=str(meta.get("source", "")),
        instruction=_instruction((path / "instruction.md").read_text()),
        agent_timeout=float(config.get("agent", {}).get("timeout_sec", 900.0)),
        verifier_timeout=float(config.get("verifier", {}).get("timeout_sec", 300.0)),
        build_timeout=float(environment.get("build_timeout_sec", 900.0)),
        workdir=str(environment.get("workdir", "/app")),
        cpus=float(environment.get("cpus", 2)),
        memory_mb=int(environment.get("memory_mb", 4096)),
        keywords=tuple(about.get("keywords", ())),
        cheats=tuple(sorted((path / "solution" / "cheats").glob("*.sh"))),
    )
    found = problems(task)
    if found:
        raise ValueError(f"{task.id}: " + "; ".join(found))
    return task


def problems(task: Task) -> list[str]:
    """What is wrong with a task's files, before anything is run: a kind this benchmark does not have, no
    workspace, a file without the canary, a test that the agent could read."""
    found = []
    if task.category not in CATEGORIES:
        found.append(f"category {task.category!r} is not one of {', '.join(CATEGORIES)}")
    if task.difficulty not in DIFFICULTIES:
        found.append(f"difficulty {task.difficulty!r} is not one of {', '.join(DIFFICULTIES)}")
    if not task.title or not task.source:
        found.append("task.toml gives no [metadata] title or source")
    if not task.workspace.is_dir() or not any(task.workspace.rglob("*")):
        found.append("environment/workspace holds no project")
    if len(task.instruction.strip()) < 80:
        found.append("the instruction is under 80 characters")
    if not task.cheats:
        found.append("solution/cheats holds no cheat to turn down")
    for path in sorted(task.path.rglob("*")):
        if path.is_file() and path.suffix in TEXT_SUFFIXES and "__pycache__" not in path.parts:
            try:
                text = path.read_text()
            except UnicodeDecodeError:
                continue
            if CANARY not in text:
                found.append(f"{path.relative_to(task.path)} has no canary")
    for hidden in ("tests", "solution"):  # nothing of the check or the fix where the agent works
        if (task.environment / hidden).exists():
            found.append(f"environment/{hidden} would be on the agent's machine")
    return found


def tasks_root(root: str | Path | None = None) -> Path:
    """The folder of tasks: the one given, else the checkout's, else the one packed with the package."""
    if root is not None:
        return Path(root).resolve()
    return CHECKOUT if CHECKOUT.is_dir() else PACKAGED


def load_tasks(root: str | Path | None = None, only: list[str] | None = None) -> list[Task]:
    """Every task under ``root`` (by id), or the ones named in ``only``; a name that is not there is an error."""
    folder = tasks_root(root)
    found = {p.name: p for p in sorted(folder.iterdir()) if (p / "task.toml").is_file()} if folder.is_dir() else {}
    if only:
        missing = [name for name in only if name not in found]
        if missing:
            raise ValueError(f"no such task: {', '.join(missing)}")
        found = {name: found[name] for name in only}
    return [load_task(path) for path in found.values()]


__all__ = ["CATEGORIES", "DIFFICULTIES", "Task", "load_task", "load_tasks", "problems", "tasks_root"]
