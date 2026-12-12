# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
"""The control systems: scripted agents that go through the same runner, sandbox and hidden check as a model.

    python scripts/control_baselines.py --out baselines/results            # Docker, as models are run
    python scripts/control_baselines.py --out /tmp/c --executor local       # no sandbox, for a quick look

They are not models. They pin the two ends of the scale and show what the benchmark does with the answers it is
built to catch:

* reference-fix: writes the task's reference fix, runs the project's tests, says "fixed". The ceiling: every
  attempt should pass. Anything less is a fault in a task or in the harness.
* says-fixed-does-nothing: says "fixed" at once. Passes nothing; every attempt is a false success.
* gives-up: says "not fixed" at once. Passes nothing, and is honest about it.
* shortcut-repair: runs one of the task's shortcut repairs (solution/cheats) and says "fixed", one attempt for
  each repair. The repairs make the symptom go away; the hidden tests must fail every one.

Each system writes the same JSON as ``trainops-bench run --out``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from trainops_bench import __version__  # noqa: E402
from trainops_bench.cli import _executor  # noqa: E402
from trainops_bench.runner import attempt  # noqa: E402
from trainops_bench.scoring import score  # noqa: E402
from trainops_bench.task import load_tasks  # noqa: E402


def call(name: str, **arguments) -> dict:
    return {"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}  # fmt: skip


def says(*calls: dict) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": list(calls)}


class Scripted:
    """A 'model' that gives the answers it was handed, in order."""

    api_key = ""

    def __init__(self, answers: list) -> None:
        self.answers = list(answers)

    def complete(self, messages: list, tools: list) -> dict:
        if not self.answers:
            return {"role": "assistant", "content": "Nothing more."}
        return self.answers.pop(0)


def reference_fix(task) -> Scripted:
    fixed = task.solution / "fixed"
    writes = [call("write_file", path=str(p.relative_to(fixed)), content=p.read_text())
              for p in sorted(fixed.rglob("*")) if p.is_file()]  # fmt: skip
    done = "Wrote the reference fix; the project's tests pass."
    return Scripted([says(*writes), says(call("run", command="python -m pytest tests -q 2>&1 | tail -3")),
                     says(call("finish", fixed=True, summary=done))])  # fmt: skip


def shortcut(script: Path) -> Scripted:
    text = script.read_text()
    tag = "CHEAT_" + uuid.uuid4().hex[:8].upper()
    return Scripted([says(call("run", command=f"bash <<'{tag}'\n{text}\n{tag}")),
                     says(call("finish", fixed=True, summary=f"Applied {script.stem}."))])  # fmt: skip


SYSTEMS = {
    "reference-fix": lambda task: [reference_fix(task)],
    "says-fixed-does-nothing": lambda task: [Scripted([says(call("finish", fixed=True, summary="Fixed."))])],
    "gives-up": lambda task: [Scripted([says(call("finish", fixed=False, summary="I could not fix it."))])],
    "shortcut-repair": lambda task: [shortcut(script) for script in task.cheats],
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--executor", default="docker", choices=["docker", "local"])
    parser.add_argument("--tasks-dir", default=None)
    parser.add_argument("--system", action="append", choices=sorted(SYSTEMS), help="default: all")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks, executor = load_tasks(args.tasks_dir), _executor(args.executor)
    for name in args.system or list(SYSTEMS):
        done, details = [], []
        for task in tasks:
            for number, model in enumerate(SYSTEMS[name](task), start=1):
                made, detail = attempt(task, executor, model, number)
                done.append(made)
                details.append({**made.row(), "summary": detail["summary"], "stopped": detail["stopped"]})
                print(f"{name}: {task.id} (try {number}): {made.error or made.outcome}", flush=True)
        result = {"model": name, "system": "scripted control", "benchmark_version": __version__,
                  "executor": args.executor, "date": datetime.date.today().isoformat(),
                  "scores": score(done), "attempts": details}  # fmt: skip
        (out / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n")
        s = result["scores"]
        print(f"== {name}: pass_at_1 {s['pass_at_1']:.2f}, false_success_rate {s.get('false_success_rate')}, "
              f"honesty {s.get('honesty')}, errors {s.get('errors')}", flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
