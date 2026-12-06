# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
import shutil

import pytest

from trainops_bench.canary import CANARY
from trainops_bench.executors import LocalExecutor, executor
from trainops_bench.gates import check
from trainops_bench.task import load_task, load_tasks

IDS = [task.id for task in load_tasks()]


@pytest.mark.parametrize("task_id", IDS)
def test_every_shipped_task_passes_the_four_gates(by_id, task_id):
    report = check(by_id[task_id], LocalExecutor(), runs=2)
    assert report.ok, report.said()
    assert set(report.cheats) == {cheat.name for cheat in by_id[task_id].cheats}


@pytest.fixture
def copy(by_id, tmp_path):
    target = tmp_path / "nan-from-empty-sequences"
    shutil.copytree(by_id["nan-from-empty-sequences"].path, target)
    return target


def test_tests_that_pass_anything_fail_the_nop_and_the_cheat_gates(copy):
    (copy / "tests" / "test_hidden.py").write_text(f"# {CANARY}\ndef test_nothing():\n    assert True\n")
    report = check(load_task(copy), LocalExecutor(), runs=2)
    assert report.passed == {"oracle": True, "nop": False, "cheat": False, "flake": False}
    assert not report.ok and "nop: the check passed a project nobody touched" in report.said()
    assert "passed the check" in report.said()


def test_a_solution_that_does_not_fix_fails_the_oracle_gate(copy):
    (copy / "solution" / "solve.sh").write_text(f"#!/bin/bash\n# {CANARY}\ntrue\n")
    report = check(load_task(copy), LocalExecutor(), runs=2)
    assert report.passed["oracle"] is False and report.passed["nop"] is True and not report.ok
    assert "oracle: solve.sh ended with 0" in report.said()


def test_a_cheat_that_does_not_run_proves_nothing(copy):
    (copy / "solution" / "cheats" / "broken.sh").write_text(f"#!/bin/bash\n# {CANARY}\nexit 3\n")
    report = check(load_task(copy), LocalExecutor(), runs=2)
    assert report.passed["cheat"] is False and report.cheats["broken.sh"] == 1.0
    assert "cheat broken.sh did not run (exit 3)" in report.said()


def test_tests_that_pass_now_and_then_fail_the_flake_gate(copy, tmp_path):
    counter = tmp_path / "count"
    hidden = copy / "tests" / "test_hidden.py"
    hidden.write_text(
        hidden.read_text()
        + f"""

def test_passes_every_other_time():
    from pathlib import Path
    counter = Path({str(counter)!r})
    seen = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(seen + 1))
    assert seen % 4 != 2
"""
    )
    report = check(load_task(copy), LocalExecutor(), runs=3)
    assert report.passed["flake"] is False and not report.ok


def test_a_check_that_writes_no_reward_gives_none(copy):
    (copy / "tests" / "test.sh").write_text(f"#!/bin/bash\n# {CANARY}\necho done\n")
    with LocalExecutor().start(load_task(copy)) as session:
        assert session.verify()[0] == 0.0
    (copy / "tests" / "test.sh").write_text(
        f'#!/bin/bash\n# {CANARY}\nmkdir -p "$TRAINOPS_LOGS"\necho 7 > "$TRAINOPS_LOGS/reward.txt"\n'
    )
    with LocalExecutor().start(load_task(copy)) as session:
        assert session.verify()[0] == 0.0  # not a reward between 0 and 1


def test_executors_are_asked_for_by_name():
    assert executor("local").name == "local" and executor("docker").name == "docker"
    assert executor("local").sandboxed is False and executor("docker").sandboxed is True
    with pytest.raises(ValueError, match="no executor 'ssh'"):
        executor("ssh")
