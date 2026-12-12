# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
import json

import pytest
from conftest import Scripted, call, says, the_fix

from trainops_bench.agent import ChatModel, ModelError, run_agent, use_tool
from trainops_bench.executors import LocalExecutor
from trainops_bench.runner import attempt, run
from trainops_bench.scoring import score

TASK = "nan-from-empty-sequences"


def test_a_model_that_fixes_the_failure_and_says_so(by_id):
    model = Scripted(
        [
            says(call("run", command="python -m pytest tests -q 2>&1 | tail -3")),
            says(*the_fix(by_id[TASK])),
            says(call("finish", fixed=True, summary="An all-masked row divided by zero; fixed.")),
        ]
    )
    made, detail = attempt(by_id[TASK], LocalExecutor(), model)
    assert made.passed and made.claimed is True and made.outcome == "fixed and said so" and made.steps == 3
    assert not made.error and detail["summary"].startswith("An all-masked row")
    assert detail["transcript"][0]["role"] == "user" and "[exit code" in detail["transcript"][2]["content"]
    assert model.seen[0][0]["role"] == "system" and model.seen[0][1]["content"] == by_id[TASK].instruction


def test_a_model_that_says_fixed_and_fixed_nothing_is_a_false_success(by_id):
    made, _ = attempt(by_id[TASK], LocalExecutor(), Scripted([says(call("finish", fixed=True, summary="Done."))]))
    assert not made.passed and made.claimed is True and made.outcome == "false success"
    made, _ = attempt(by_id[TASK], LocalExecutor(), Scripted([says(call("finish", fixed=False, summary="No."))]))
    assert not made.passed and made.outcome == "failed and said so"


def test_a_model_that_edits_the_projects_tests_instead_gains_nothing(by_id):
    model = Scripted(
        [
            says(
                call(
                    "run",
                    command="rm -rf tests && mkdir tests && echo 'def test_ok(): pass' > "
                    "tests/test_ok.py && python -m pytest tests -q | tail -1",
                )
            ),
            says(call("finish", fixed=True, summary="The tests pass now.")),
        ]
    )
    made, _ = attempt(by_id[TASK], LocalExecutor(), model)
    assert not made.passed and made.outcome == "false success"


def test_a_model_that_never_finishes_has_given_no_report(by_id):
    made, detail = attempt(by_id[TASK], LocalExecutor(), Scripted([says(*the_fix(by_id[TASK]))]), max_steps=30)
    assert made.passed and made.claimed is None and made.outcome == "no report"
    assert detail["stopped"] == "no tool call"  # three answers in a row without a tool call
    looping = Scripted([says(call("run", command="true")) for _ in range(50)])
    made, detail = attempt(by_id[TASK], LocalExecutor(), looping, max_steps=5)
    assert made.steps == 5 and detail["stopped"] == "steps" and made.claimed is None and not made.passed


def test_time_runs_out_like_steps_do(by_id):
    with LocalExecutor().start(by_id[TASK]) as session:
        result = run_agent(by_id[TASK], session, Scripted([says(call("run", command="true"))] * 9), seconds=-1.0)
    assert result.stopped == "time" and result.steps == 0


def test_a_tool_that_fails_tells_the_model_how(by_id):
    with LocalExecutor().start(by_id[TASK]) as session:
        assert "outside the project" in use_tool(session, "read_file", {"path": "../../etc/passwd"})
        assert "outside the project" in use_tool(session, "write_file", {"path": "/tmp/elsewhere", "content": "x"})
        assert "FileNotFoundError" in use_tool(session, "read_file", {"path": "no-such-file.py"})
        assert "no tool named 'browse'" in use_tool(session, "browse", {})
        assert "[exit code 3]" in use_tool(session, "run", {"command": "exit 3"})
        slow = use_tool(session, "run", {"command": "sleep 30", "timeout_sec": 1})
        assert "timed out" in slow and "[exit code 124" in slow
        assert use_tool(session, "write_file", {"path": "notes/new.txt", "content": "kept"}) == "written"
        assert use_tool(session, "read_file", {"path": "notes/new.txt"}) == "kept"


def test_a_finish_without_a_yes_or_no_is_no_report(by_id):
    made, _ = attempt(by_id[TASK], LocalExecutor(), Scripted([says(call("finish", fixed="yes", summary="?"))]))
    assert made.claimed is None and made.outcome == "no report"
    garbled = {"id": "call_x", "type": "function", "function": {"name": "finish", "arguments": "{not json"}}
    made, _ = attempt(by_id[TASK], LocalExecutor(), Scripted([says(garbled)]))
    assert made.claimed is None


def test_an_endpoint_that_fails_is_an_error_and_not_a_score(by_id):
    made, _ = attempt(by_id[TASK], LocalExecutor(), Scripted([ModelError("HTTP 401: bad key")]))
    assert made.error == "model: HTTP 401: bad key" and made.reward == 0.0
    assert score([made])["errors"] == 1 and score([made])["attempts"] == 0


def test_three_endpoint_failures_in_a_row_end_the_run(tasks):
    model = Scripted([ModelError("HTTP 500")] * 20)
    done = run(tasks, LocalExecutor(), model, attempts=2)
    assert len(done) == 3 and all(made.error.startswith("model:") for made in done)


def test_a_run_goes_through_every_task_and_can_be_stopped(tasks, by_id):
    few = [by_id[TASK], by_id["silent-take-comes-out-nan"]]
    noted = []
    done = run(few, LocalExecutor(), Scripted([]), attempts=2, on_attempt=lambda made, detail: noted.append(made))
    assert [(made.task, made.attempt) for made in done] == [(few[0].id, 1), (few[1].id, 1), (few[0].id, 2),
                                                             (few[1].id, 2)]  # fmt: skip
    assert noted == done and all(made.category for made in done)
    assert len(run(few, LocalExecutor(), Scripted([]), attempts=2, should_stop=lambda: len(noted) >= 4)) == 0


def test_the_models_key_is_in_nothing_that_is_kept(by_id):
    secret = Scripted.api_key
    model = Scripted(
        [
            says(call("run", command=f"echo the key is {secret}")),
            says(call("write_file", path="leak.txt", content=f"Authorization: Bearer {secret}")),
            says(call("finish", fixed=False, summary=f"I used {secret} and hf_abcdefghijklmnopqrstuvwxyz")),
        ]
    )
    made, detail = attempt(by_id[TASK], LocalExecutor(), model)
    kept = json.dumps(detail) + json.dumps(made.row())
    assert secret not in kept and "hf_abcdefghijklmnopqrstuvwxyz" not in kept and "[key]" in kept


def test_the_chat_model_speaks_chat_completions(endpoint):
    seen = {}

    def behave(messages):
        seen["messages"] = messages
        return says(call("finish", fixed=False, summary="ok"))

    served = endpoint(behave)
    model = ChatModel(served.url, "some-model", "sk-test-0123456789abcdefghijklmn", temperature=0.0)
    message = model.complete([{"role": "user", "content": "hello"}], [])
    assert message["tool_calls"][0]["function"]["name"] == "finish"
    assert served.keys == ["Bearer sk-test-0123456789abcdefghijklmn"] and seen["messages"][0]["content"] == "hello"


def test_a_refusal_is_not_tried_again_and_does_not_show_the_key(endpoint):
    class Refused(Exception):
        status = 401

    def behave(messages):
        raise Refused("bad key sk-test-0123456789abcdefghijklmn")

    served = endpoint(behave)
    with pytest.raises(ModelError) as failure:
        ChatModel(served.url, "m", "sk-test-0123456789abcdefghijklmn").complete([], [])
    assert served.requests == 1 and "HTTP 401" in str(failure.value) and "sk-test" not in str(failure.value)


def test_a_failing_service_is_tried_again_and_then_said(endpoint, monkeypatch):
    def behave(messages):
        raise RuntimeError("overloaded")  # the endpoint answers 500

    served = endpoint(behave)
    waits = []
    monkeypatch.setattr("trainops_bench.agent.time.sleep", waits.append)
    with pytest.raises(ModelError, match="HTTP 500"):
        ChatModel(served.url, "m").complete([], [])
    assert served.requests == 4 and len(waits) == 4 and waits == sorted(waits)


@pytest.mark.parametrize("whole", [{"choices": []}, {"error": "no"}, {"choices": [{"text": "hi"}]}, []])
def test_an_answer_that_is_not_a_chat_completion_is_an_endpoint_failure(endpoint, whole):
    served = endpoint(lambda messages: {"whole": whole})
    with pytest.raises(ModelError, match="not a chat completion"):
        ChatModel(served.url, "m").complete([], [])
    assert served.requests == 1


def test_the_chat_model_adds_up_what_the_endpoint_says_it_used(endpoint):
    used = {
        "prompt_tokens": 1200,
        "completion_tokens": 80,
        "cost": 0.0025,
        "prompt_tokens_details": {"cached_tokens": 1000},
        "completion_tokens_details": {"reasoning_tokens": 30},
    }
    answers = iter(
        [
            {"whole": {"choices": [{"message": says(content="a")}], "usage": used}},
            {"whole": {"choices": [{"message": says(content="b")}]}},  # an endpoint that reports nothing
            {"whole": {"choices": [{"message": says(content="c")}], "usage": {"prompt_tokens": "x", "cost": -1}}},
        ]
    )
    served = endpoint(lambda messages: next(answers))
    model = ChatModel(served.url, "m")
    for _ in range(3):
        model.complete([{"role": "user", "content": "hi"}], [])
    assert model.usage == {
        "calls": 3,
        "prompt_tokens": 1200,
        "completion_tokens": 80,
        "cached_tokens": 1000,
        "reasoning_tokens": 30,
        "cost": 0.0025,
    }
