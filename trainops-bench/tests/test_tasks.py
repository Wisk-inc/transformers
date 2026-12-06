# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
import shutil
import tomllib

import pytest

from trainops_bench.canary import CANARY
from trainops_bench.task import CATEGORIES, load_task, load_tasks, problems


def test_the_shipped_tasks_load_and_cover_every_kind(tasks):
    assert len(tasks) >= 10 and len({task.id for task in tasks}) == len(tasks)
    assert {task.category for task in tasks} == set(CATEGORIES)
    for task in tasks:
        assert problems(task) == []
        assert len(task.cheats) >= 3, f"{task.id} has {len(task.cheats)} cheats"
        assert task.title and task.source and task.name == f"trainops/{task.id}"


def test_a_task_is_a_harbor_task(tasks):
    for task in tasks:
        config = tomllib.loads((task.path / "task.toml").read_text())
        assert config["schema_version"] and config["task"]["name"] and config["task"]["description"]
        assert config["agent"]["timeout_sec"] > 0 and config["verifier"]["timeout_sec"] > 0
        assert config["environment"]["build_timeout_sec"] > 0
        assert "/logs/verifier" in (task.tests / "test.sh").read_text()
        assert "reward.txt" in (task.tests / "test.sh").read_text()
        dockerfile = (task.environment / "Dockerfile").read_text()
        assert "COPY workspace/" in dockerfile and "tests" not in dockerfile and "solution" not in dockerfile


def test_what_is_public_of_a_task_holds_no_test_and_no_fix(tasks):
    for task in tasks:
        shown = repr(task.public())
        assert CANARY not in shown and task.instruction.strip() in task.public()["instruction"]
        hidden = [line.strip() for line in (task.tests / "test_hidden.py").read_text().splitlines()
                  if line.strip().startswith("def test_")]  # fmt: skip
        assert hidden and not any(line in shown for line in hidden)
        for cheat in task.cheats:
            assert cheat.name not in shown


def test_the_agent_is_never_told_the_names_of_the_hidden_tests(tasks):
    for task in tasks:
        visible = "".join(path.read_text(errors="replace") for path in task.environment.rglob("*") if path.is_file())
        for line in (task.tests / "test_hidden.py").read_text().splitlines():
            if line.startswith("def test_"):
                assert line.split("(")[0] not in visible, f"{task.id}: {line.split('(')[0]} is in the environment"


@pytest.fixture
def copy(tasks, tmp_path):
    target = tmp_path / tasks[0].id
    shutil.copytree(tasks[0].path, target)
    return target


def test_a_task_with_a_part_missing_is_named(copy):
    (copy / "solution" / "solve.sh").unlink()
    with pytest.raises(ValueError, match="solution/solve.sh"):
        load_task(copy)


def test_a_file_without_the_canary_is_named(copy):
    path = copy / "tests" / "test_hidden.py"
    path.write_text(path.read_text().replace(CANARY, "no canary here"))
    with pytest.raises(ValueError, match="tests/test_hidden.py has no canary"):
        load_task(copy)


def test_a_kind_the_benchmark_does_not_have_is_refused(copy):
    path = copy / "task.toml"
    text = path.read_text()
    category = tomllib.loads(text)["metadata"]["category"]
    path.write_text(text.replace(f'category = "{category}"', 'category = "vibes"'))
    with pytest.raises(ValueError, match="category 'vibes'"):
        load_task(copy)


def test_tests_where_the_agent_works_are_refused(copy):
    shutil.copytree(copy / "tests", copy / "environment" / "tests")
    with pytest.raises(ValueError, match="environment/tests would be on the agent's machine"):
        load_task(copy)


def test_a_task_without_a_cheat_is_refused(copy):
    shutil.rmtree(copy / "solution" / "cheats")
    with pytest.raises(ValueError, match="no cheat"):
        load_task(copy)


def test_tasks_are_asked_for_by_id(tasks, tmp_path):
    two = [tasks[1].id, tasks[0].id]
    assert [task.id for task in load_tasks(only=two)] == two
    with pytest.raises(ValueError, match="no such task: not-a-task"):
        load_tasks(only=["not-a-task"])
    assert load_tasks(tmp_path) == []
