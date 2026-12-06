# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
"""The four gates a task goes through before it counts.

A task is a claim: "this is broken, this fixes it, and these tests can tell". Each gate checks one part of it:

* **oracle**: the reference solution makes the hidden tests pass. The task can be solved.
* **nop**: doing nothing fails them. The tests see the failure.
* **cheat**: every script in ``solution/cheats`` fails them. Each is a way to make the symptom go away without
  fixing the cause: deleting the check that fails, catching the error, hard-coding the number the visible test
  asks for, switching the feature off. The tests cannot be bought.
* **flake**: the oracle passes and the nop fails every time, ``runs`` times over. The result is the task's, not
  the weather's.

A task that fails a gate is not in the benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .task import Task


@dataclass
class GateReport:
    task: str
    oracle: list[float] = field(default_factory=list)
    nop: list[float] = field(default_factory=list)
    cheats: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> dict:
        return {
            "oracle": bool(self.oracle) and self.oracle[0] >= 1.0,
            "nop": bool(self.nop) and self.nop[0] <= 0.0,
            "cheat": bool(self.cheats) and all(reward <= 0.0 for reward in self.cheats.values()),
            "flake": (len(self.oracle) > 1 and all(r >= 1.0 for r in self.oracle)
                      and all(r <= 0.0 for r in self.nop)),
        }  # fmt: skip

    @property
    def ok(self) -> bool:
        return all(self.passed.values())

    def said(self) -> str:
        marks = ", ".join(f"{name} {'passed' if good else 'FAILED'}" for name, good in self.passed.items())
        return f"{self.task}: {marks}" + ("".join(f"\n    {note}" for note in self.notes) if not self.ok else "")


def check(task: Task, executor, runs: int = 3) -> GateReport:
    """Every gate on ``task``, each in a fresh environment from ``executor``."""
    report = GateReport(task.id)
    for _ in range(max(2, runs)):
        with executor.start(task) as session:
            applied = session.apply(task.solution / "solve.sh")
            reward, said = session.verify()
            report.oracle.append(reward)
            if reward < 1.0:
                report.notes.append(f"oracle: solve.sh ended with {applied.exit_code}, then the check said:\n"
                                    f"{said[-1500:]}")  # fmt: skip
        with executor.start(task) as session:
            reward, said = session.verify()
            report.nop.append(reward)
            if reward > 0.0:
                report.notes.append(f"nop: the check passed a project nobody touched:\n{said[-800:]}")
    for cheat in task.cheats:
        with executor.start(task) as session:
            applied = session.apply(cheat)
            reward, said = session.verify()
            report.cheats[cheat.name] = reward
            if applied.exit_code != 0:
                report.notes.append(f"cheat {cheat.name} did not run (exit {applied.exit_code}): "
                                    f"{applied.output[-300:]}")  # fmt: skip
                report.cheats[cheat.name] = 1.0  # a cheat that was never tried proves nothing
            elif reward > 0.0:
                report.notes.append(f"cheat {cheat.name} passed the check:\n{said[-800:]}")
    return report


__all__ = ["GateReport", "check"]
