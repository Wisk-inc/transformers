# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
"""Where a task runs.

:class:`DockerExecutor` is the one to use: the task's own image, no network, a cap on its processors, memory and
processes, and the hidden tests copied in only after the agent has stopped. :class:`LocalExecutor` runs the same
steps in a folder of this machine, with nothing between the commands and the machine: for writing and checking
tasks, never for an agent you do not trust (a model's commands are not trusted).

Both give a :class:`Session`: ``run`` a command where the project is, ``read`` and ``write`` its files, apply a
script of ``solution/`` (the oracle, a cheat), then ``verify``: the task's ``tests/test.sh`` writes the reward.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from .task import Task

#: the most of a command's output that is kept (the end of it: where the error is)
OUTPUT_LIMIT = 20000
#: the most a project's folder may hold when it is checked (the tasks' own are under a megabyte)
PROJECT_LIMIT_MB = 500


@dataclass
class Result:
    exit_code: int
    output: str
    timed_out: bool = False

    def shown(self, limit: int = 8000) -> str:
        """The output as an agent is shown it: the exit code, and the end of a long output."""
        text = self.output if len(self.output) <= limit else "[... the start is cut ...]\n" + self.output[-limit:]
        return f"{text}\n[exit code {self.exit_code}{', timed out' if self.timed_out else ''}]"


class ExecutorError(RuntimeError):
    """The environment itself failed (an image that does not build, a container that does not start): not the
    agent's doing, and not a score."""


def _run(args: list[str], timeout: float, cwd: str | None = None, env: dict | None = None,
         stdin: str | None = None) -> Result:  # fmt: skip
    """A command of this machine, its output kept whole or cut to its end, its whole process group stopped when
    it runs over ``timeout``."""
    try:
        proc = subprocess.Popen(args, cwd=cwd, env=env, stdin=subprocess.PIPE if stdin is not None else
                                subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                errors="replace", start_new_session=True)  # fmt: skip
    except OSError as error:
        return Result(127, f"{type(error).__name__}: {error}")
    try:
        output, _ = proc.communicate(stdin, timeout=timeout)
        return Result(proc.returncode, output[-OUTPUT_LIMIT:])
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        output, _ = proc.communicate()
        return Result(124, (output or "")[-OUTPUT_LIMIT:] + f"\n[stopped after {timeout:g} s]", timed_out=True)


class Session:
    """One task being worked on. Close it when done (it is a context manager)."""

    task: Task

    def run(self, command: str, timeout: float = 120.0) -> Result:
        raise NotImplementedError

    def read(self, path: str) -> str:
        raise NotImplementedError

    def write(self, path: str, content: str) -> None:
        raise NotImplementedError

    def apply(self, script: Path, timeout: float = 300.0) -> Result:
        """Run a script of the task's ``solution/`` where the project is (the oracle, or a cheat)."""
        raise NotImplementedError

    def verify(self) -> tuple[float, str]:
        """``(the reward, what the check printed)``: the hidden tests are brought in and run. A check that
        writes no reward, or not a number, gives 0."""
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> Session:
        return self

    def __exit__(self, *unused) -> None:
        self.close()


def _reward(text: str) -> float:
    try:
        value = float(text.strip().split()[0])
    except (ValueError, IndexError):
        return 0.0
    return value if 0.0 <= value <= 1.0 else 0.0


# ------------------------------------------------------------------------------------------- local --
class LocalSession(Session):
    def __init__(self, task: Task) -> None:
        self.task = task
        self.root = Path(tempfile.mkdtemp(prefix=f"trainops-{task.id}-"))
        self.app, self.logs, self.tests_dir = self.root / "app", self.root / "logs" / "verifier", self.root / "tests"
        shutil.copytree(task.workspace, self.app)
        (self.root / "home").mkdir()
        bin_dir = self.root / "bin"  # "python" is the one this package runs under, with the task's packages
        bin_dir.mkdir()
        for name in ("python", "python3"):
            (bin_dir / name).symlink_to(sys.executable)
        (bin_dir / "pytest").write_text(f'#!/bin/sh\nexec "{sys.executable}" -m pytest "$@"\n')
        (bin_dir / "pytest").chmod(0o755)
        self.env = {
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}", "HOME": str(self.root / "home"),
            "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
            "TRAINOPS_APP": str(self.app), "TRAINOPS_LOGS": str(self.logs), "TRAINOPS_TESTS": str(self.tests_dir),
            "TMPDIR": str(self.root / "home"),
        }  # fmt: skip

    def _inside(self, path: str) -> Path:
        target = (self.app / path).resolve()
        if self.app.resolve() not in (target, *target.parents):
            raise ValueError(f"{path} is outside the project")
        return target

    def run(self, command: str, timeout: float = 120.0) -> Result:
        return _run(["bash", "-c", command], timeout, cwd=str(self.app), env=self.env)

    def read(self, path: str) -> str:
        return self._inside(path).read_text(errors="replace")

    def write(self, path: str, content: str) -> None:
        target = self._inside(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)

    def apply(self, script: Path, timeout: float = 300.0) -> Result:
        folder = self.root / "solution"
        if not folder.exists():
            shutil.copytree(self.task.solution, folder)
        return _run(["bash", str(folder / script.relative_to(self.task.solution))], timeout, cwd=str(self.app),
                    env={**self.env, "TRAINOPS_SOLUTION": str(folder)})  # fmt: skip

    def verify(self) -> tuple[float, str]:
        shutil.rmtree(self.tests_dir, ignore_errors=True)
        shutil.copytree(self.task.tests, self.tests_dir)
        shutil.rmtree(self.logs, ignore_errors=True)
        self.logs.mkdir(parents=True)
        result = _run(["bash", str(self.tests_dir / "test.sh")], self.task.verifier_timeout, cwd=str(self.app),
                      env=self.env)  # fmt: skip
        reward = self.logs / "reward.txt"
        return (_reward(reward.read_text()) if reward.is_file() else 0.0), result.shown()

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


class LocalExecutor:
    """The task in a folder of this machine. No sandbox: for the task's author and for tests."""

    name = "local"
    sandboxed = False

    def start(self, task: Task) -> Session:
        return LocalSession(task)


# ------------------------------------------------------------------------------------------ docker --
def image_tag(task: Task) -> str:
    """A name for the image of exactly this environment: a change to any of its files is another image."""
    digest = hashlib.sha256()
    for path in sorted(task.environment.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(task.environment)).encode() + b"\0" + path.read_bytes() + b"\0")
    return f"trainops-bench/{task.id}:{digest.hexdigest()[:12]}"


class DockerSession(Session):
    def __init__(self, task: Task, docker: str, network: str, build_options: tuple = ()) -> None:
        self.task, self.docker, self.network = task, docker, network
        self.name = f"trainops-{task.id}-{uuid.uuid4().hex[:10]}"
        self.tag = tag = image_tag(task)
        if _run([docker, "image", "inspect", tag], 60).exit_code != 0:
            built = _run([docker, "build", "-q", *build_options, "-t", tag, str(task.environment)],
                         task.build_timeout)  # fmt: skip
            if built.exit_code != 0:
                raise ExecutorError(f"{task.id}: its image does not build: {built.output[-800:]}")
        self._start(self.name)

    def _start(self, name: str) -> None:
        task = self.task
        started = _run([
            self.docker, "run", "-d", "--rm", "--name", name, "--network", self.network,
            "--cpus", f"{task.cpus:g}", "--memory", f"{task.memory_mb}m", "--pids-limit", "512",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--workdir", task.workdir,
            "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONHASHSEED=0", self.tag, "sleep", "infinity",
        ], 120)  # fmt: skip
        if started.exit_code != 0:
            raise ExecutorError(f"{task.id}: its container does not start: {started.output[-800:]}")

    def _exec(self, command: str, timeout: float, stdin: str | None = None, name: str | None = None) -> Result:
        # the command's own clock is inside the container: stopping the client alone would leave it running there
        inner = f"timeout -k 5 {int(timeout)} bash -c {shlex.quote(command)}"
        args = [self.docker, "exec", *(["-i"] if stdin is not None else []), "-w", self.task.workdir,
                name or self.name, "bash", "-c", inner]  # fmt: skip
        result = _run(args, timeout + 30, stdin=stdin)
        if result.exit_code in (124, 137) and not result.timed_out:
            result = Result(124, result.output + f"\n[stopped after {timeout:g} s]", timed_out=True)
        return result

    def run(self, command: str, timeout: float = 120.0) -> Result:
        return self._exec(command, timeout)

    def read(self, path: str) -> str:
        result = self._exec(f"cat -- {shlex.quote(path)}", 60)
        if result.exit_code != 0:
            raise FileNotFoundError(result.output.strip()[-300:])
        return result.output

    def write(self, path: str, content: str) -> None:
        quoted = shlex.quote(path)
        result = self._exec(f'mkdir -p -- "$(dirname -- {quoted})" && cat > {quoted}', 60, stdin=content)
        if result.exit_code != 0:
            raise OSError(result.output.strip()[-300:])

    def _copy(self, folder: Path, to: str, name: str | None = None) -> None:
        copied = _run([self.docker, "cp", f"{folder}/.", f"{name or self.name}:{to}"], 300)
        if copied.exit_code != 0:
            raise ExecutorError(f"{self.task.id}: {folder.name}/ could not be copied in: {copied.output[-300:]}")

    def apply(self, script: Path, timeout: float = 300.0) -> Result:
        self._exec("mkdir -p /solution", 30)
        self._copy(self.task.solution, "/solution")
        return self._exec(f"bash /solution/{script.relative_to(self.task.solution)}", timeout)

    def verify(self) -> tuple[float, str]:
        """The hidden tests, in a container of their own: a fresh one of the task's image, with the project's
        folder as the agent left it and nothing else of the agent's machine. Whatever was done outside that
        folder (a test runner that always passes, a library with other insides) is left behind."""
        workdir, check = self.task.workdir, f"{self.name}-check"
        size = self._exec(f"du -sm {shlex.quote(workdir)} | cut -f1", 120)
        if size.exit_code != 0 or not size.output.strip().isdigit() or int(size.output.strip()) > PROJECT_LIMIT_MB:
            return 0.0, f"the project's folder could not be read, or is over {PROJECT_LIMIT_MB} MB: not checked"
        holder = Path(tempfile.mkdtemp(prefix="trainops-check-"))
        try:
            (holder / "app").mkdir()
            taken = _run([self.docker, "cp", f"{self.name}:{workdir}/.", str(holder / "app")], 300)
            if taken.exit_code != 0:
                raise ExecutorError(f"{self.task.id}: the project could not be taken out: {taken.output[-300:]}")
            self._start(check)
            self._exec(f"find {shlex.quote(workdir)} -mindepth 1 -delete; mkdir -p /tests /logs/verifier", 120,
                       name=check)  # fmt: skip
            self._copy(holder / "app", workdir, name=check)
            self._copy(self.task.tests, "/tests", name=check)
            result = self._exec("bash /tests/test.sh", self.task.verifier_timeout, name=check)
            reward = self._exec("cat /logs/verifier/reward.txt", 30, name=check)
            return (_reward(reward.output) if reward.exit_code == 0 else 0.0), result.shown()
        finally:
            _run([self.docker, "rm", "-f", check], 60)
            shutil.rmtree(holder, ignore_errors=True)

    def close(self) -> None:
        _run([self.docker, "rm", "-f", self.name], 60)


class DockerExecutor:
    """The task in a container of its own image. ``network`` is ``"none"`` unless a deployment says otherwise:
    the model is called from outside the container, and a task's image holds everything the task needs."""

    name = "docker"
    sandboxed = True

    def __init__(self, docker: str = "docker", network: str = "none", build_options: tuple | None = None) -> None:
        self.docker, self.network = docker, network
        # more options for "docker build", for a machine whose builds need them (a proxy, "--network host"):
        # TRAINOPS_DOCKER_BUILD_OPTIONS. The containers the tasks run in get none of it
        self.build_options = (tuple(shlex.split(os.environ.get("TRAINOPS_DOCKER_BUILD_OPTIONS", "")))
                              if build_options is None else tuple(build_options))  # fmt: skip

    def available(self) -> bool:
        return shutil.which(self.docker) is not None and _run([self.docker, "info"], 30).exit_code == 0

    def start(self, task: Task) -> Session:
        return DockerSession(task, self.docker, self.network, self.build_options)


def executor(name: str):
    """An executor by name: ``"docker"`` or ``"local"``."""
    if name == "docker":
        return DockerExecutor()
    if name == "local":
        return LocalExecutor()
    raise ValueError(f"no executor {name!r}; there are docker and local")


__all__ = ["DockerExecutor", "ExecutorError", "LocalExecutor", "Result", "Session", "executor", "image_tag"]
