# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
import json

import pytest
from conftest import fixes, lies, stored

from trainops_bench import cli
from trainops_bench.redact import redact
from trainops_bench.store import Store, key_hash


def test_the_tasks_are_listed(capsys, tasks):
    assert cli.main(["list"]) == 0
    printed = capsys.readouterr().out.strip().splitlines()
    assert len(printed) == len(tasks) and all(task.id in line for task, line in zip(tasks, printed, strict=True))


def test_verify_says_which_gates_a_task_passes(capsys):
    assert cli.main(["verify", "silent-take-comes-out-nan", "--executor", "local", "--runs", "2"]) == 0
    printed = capsys.readouterr().out
    assert "silent-take-comes-out-nan: oracle passed, nop passed, cheat passed, flake passed" in printed
    assert "1 of 1 tasks passed every gate" in printed
    with pytest.raises(ValueError, match="no such task"):
        cli.main(["verify", "not-a-task", "--executor", "local"])


def test_a_model_is_benchmarked_from_the_command_line(capsys, tmp_path, endpoint, by_id, monkeypatch):
    two = ["nan-from-empty-sequences", "silent-take-comes-out-nan"]
    served = endpoint(fixes({by_id[name].instruction: by_id[name] for name in two}))
    monkeypatch.setenv("MODEL_KEY_FOR_TEST", "sk-test-cli-key-0123456789abcdef")
    out = tmp_path / "scores.json"
    code = cli.main(["run", "--base-url", served.url, "--model", "scripted", "--api-key-env", "MODEL_KEY_FOR_TEST",
                     "--task", two[0], "--task", two[1], "--attempts", "2", "--executor", "local",
                     "--out", str(out)])  # fmt: skip
    assert code == 0 and set(served.keys) == {"Bearer sk-test-cli-key-0123456789abcdef"}
    kept = json.loads(out.read_text())
    assert kept["scores"]["pass_at_1"] == 1.0 and kept["scores"]["pass_all"]["2"] == 1.0
    assert len(kept["attempts"]) == 4 and "sk-test-cli-key" not in out.read_text()
    assert "fixed and said so" in capsys.readouterr().out


def test_a_false_success_is_printed_as_one(capsys, endpoint):
    code = cli.main(["run", "--base-url", endpoint(lies).url, "--model", "liar", "--task",
                     "silent-take-comes-out-nan", "--executor", "local"])  # fmt: skip
    printed = capsys.readouterr().out
    assert code == 0 and "false success" in printed and '"false_success_rate": 1.0' in printed


def test_a_key_is_never_taken_from_the_command_line(monkeypatch):
    monkeypatch.delenv("NOT_SET_ANYWHERE", raising=False)
    with pytest.raises(SystemExit, match="NOT_SET_ANYWHERE is empty"):
        cli.main(["run", "--base-url", "http://127.0.0.1:9/v1", "--model", "m", "--api-key-env",
                  "NOT_SET_ANYWHERE", "--executor", "local"])  # fmt: skip
    with pytest.raises(SystemExit):
        cli.main(["run", "--base-url", "http://127.0.0.1:9/v1", "--model", "m", "--api-key", "sk-on-the-line"])


def test_the_operator_makes_a_key_and_only_its_hash_is_kept(capsys, tmp_path):
    database = tmp_path / "trainops.db"
    assert cli.main(["key", "someone", "--database", str(database)]) == 0
    key = capsys.readouterr().out.split(": ", 1)[1].split()[0]
    assert key.startswith("tob_") and key.encode() not in stored(database)
    store = Store(database)
    owner = store.key_owner(key)
    assert owner["name"] == "someone" and store.key_owner(key + "x") is None and store.key_owner("") is None
    assert key_hash(key).encode() in stored(database) and b"someone" in stored(database)
    assert store.revoke_key(owner["id"]) and store.key_owner(key) is None


def test_keys_are_blanked_wherever_they_stand():
    text = (
        "Authorization: Bearer abcdefghijklmnop1234 and sk-proj-abcdefghijklmnopqrstuv, "
        "hf_abcdefghijklmnopqrstuvwx, ghp_abcdefghijklmnopqrstuvwx, api_key=abcdef1234567890, mine-123456"
    )
    blanked = redact(text, also=("mine-123456", ""))
    for secret in ("abcdefghijklmnop1234", "sk-proj-", "hf_abcdef", "ghp_abcdef", "abcdef1234567890", "mine-123456"):
        assert secret not in blanked
    assert blanked.count("[key]") == 6
    assert redact("step 12 of 40: loss 0.25, token count 512") == "step 12 of 40: loss 0.25, token count 512"


def test_a_run_stops_at_the_cost_limit_and_writes_what_it_used(capsys, tmp_path, endpoint, monkeypatch):
    from conftest import call, says

    def costly(messages):
        return {
            "whole": {
                "choices": [{"message": says(call("finish", fixed=False, summary="no"))}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.6},
            }
        }

    out = tmp_path / "scores.json"
    code = cli.main(
        [
            "run",
            "--base-url",
            endpoint(costly).url,
            "--model",
            "dear",
            "--executor",
            "local",
            "--max-cost",
            "1.0",
            "--extra",
            '{"usage": {"include": true}}',
            "--out",
            str(out),
        ]
    )
    assert code == 0
    kept = json.loads(out.read_text())
    assert len(kept["attempts"]) == 2 and kept["attempts_planned"] == 10  # 0.6, then 1.2: the limit is passed
    assert kept["usage"]["cost"] == pytest.approx(1.2) and kept["extra"] == {"usage": {"include": True}}
    assert "stopped at the cost limit after 2 of 10 attempts" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="JSON object"):
        cli.main(["run", "--base-url", "http://127.0.0.1:9/v1", "--model", "m", "--extra", "[1]"])


def test_transcripts_are_kept_only_when_asked_for(tmp_path, endpoint):
    from conftest import gives_up

    url = endpoint(gives_up).url
    for flag, out in (([], tmp_path / "plain.json"), (["--transcripts"], tmp_path / "full.json")):
        cli.main(["run", "--base-url", url, "--model", "m", "--executor", "local", "--task",
                  "nan-from-empty-sequences", "--out", str(out), *flag])  # fmt: skip
    plain, full = (json.loads((tmp_path / name).read_text())["attempts"][0] for name in ("plain.json", "full.json"))
    assert "transcript" not in plain and full["transcript"][0]["role"] == "user"
