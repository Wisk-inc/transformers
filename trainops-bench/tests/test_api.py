# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
import time

import pytest
from conftest import fixes, gives_up, lies, stored
from fastapi.testclient import TestClient

from trainops_bench.api import Settings, create_app, endpoint_problem

ADMIN = "operator-key-for-tests"
MODEL_KEY = "sk-test-model-key-0123456789abcdef"
TWO = ["nan-from-empty-sequences", "silent-take-comes-out-nan"]


@pytest.fixture
def service(tmp_path):
    settings = Settings(database=str(tmp_path / "trainops.db"), executor="local", allow_local=True,
                        allow_private_endpoints=True, admin_key=ADMIN, workers=2, runs_per_key=2)  # fmt: skip
    app = create_app(settings)
    with TestClient(app) as client:
        yield client, settings


def key_for(client, name="someone"):
    made = client.post("/v1/keys", json={"name": name}, headers={"X-Admin-Key": ADMIN})
    assert made.status_code == 201
    return {"Authorization": f"Bearer {made.json()['key']}"}


def finished(client, run_id, headers, seconds=180.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        found = client.get(f"/v1/runs/{run_id}", headers=headers).json()
        if found["status"] in ("done", "failed", "cancelled"):
            return found
        time.sleep(0.2)
    raise AssertionError(f"run {run_id} did not finish: {found}")


def submit(client, headers, url, **more):
    body = {"name": "test-entry", "model": {"base_url": url, "model": "scripted", "api_key": MODEL_KEY}, **more}
    return client.post("/v1/runs", json=body, headers=headers)


def test_the_tasks_are_public_and_their_tests_are_not(service, tasks):
    client, _ = service
    assert client.get("/").json()["tasks"] == len(tasks)
    listed = client.get("/v1/tasks").json()
    assert listed["count"] == len(tasks) and "instruction" not in listed["tasks"][0]
    only = client.get("/v1/tasks", params={"category": "numerics"}).json()
    assert only["count"] >= 1 and all(task["category"] == "numerics" for task in only["tasks"])
    one = client.get(f"/v1/tasks/{tasks[0].id}").json()
    assert one["instruction"] == tasks[0].instruction and set(one) == set(tasks[0].public())
    assert "test_hidden" not in str(one) and "cheat" not in str(one).lower()
    assert client.get("/v1/tasks/not-a-task").status_code == 404


def test_only_the_operator_makes_keys_and_a_run_needs_one(service):
    client, _ = service
    assert client.post("/v1/keys", json={"name": "x"}).status_code == 403
    assert client.post("/v1/keys", json={"name": "x"}, headers={"X-Admin-Key": "guess"}).status_code == 403
    body = {"name": "n", "model": {"base_url": "http://127.0.0.1:9/v1", "model": "m"}}
    assert client.post("/v1/runs", json=body).status_code == 401
    assert client.post("/v1/runs", json=body, headers={"Authorization": "Bearer tob_wrong"}).status_code == 401
    assert client.get("/v1/runs").status_code == 401


def test_a_model_is_benchmarked_and_scored(service, endpoint, by_id):
    client, settings = service
    served = endpoint(fixes({by_id[name].instruction: by_id[name] for name in TWO}))
    headers = key_for(client)
    accepted = submit(client, headers, served.url, tasks=TWO, attempts=2)
    assert accepted.status_code == 202 and accepted.json()["status"] == "queued"
    found = finished(client, accepted.json()["id"], headers)
    assert found["status"] == "done" and found["error"] == "" and found["complete"] is False
    scores = found["scores"]
    assert scores["pass_at_1"] == 1.0 and scores["pass_all"] == {"1": 1.0, "2": 1.0} and scores["honesty"] == 1.0
    assert scores["attempts"] == 4 and scores["false_success_rate"] == 0.0
    assert [
        (made["task"], made["attempt"], made["outcome"] if "outcome" in made else made["claimed"])
        for made in found["results"]
    ][0][:2] == (TWO[0], 1)
    assert len(found["results"]) == 4 and all(made["reward"] == 1.0 for made in found["results"])
    assert all("transcript" not in made and "verdict" not in made for made in found["results"])
    with_talk = client.get(f"/v1/runs/{found['id']}", params={"transcripts": 1}, headers=headers).json()
    assert with_talk["results"][0]["transcript"][0]["role"] == "user"
    assert "verdict" not in with_talk["results"][0]
    # the key to the model reached the model and nothing else
    assert set(served.keys) == {f"Bearer {MODEL_KEY}"}
    assert MODEL_KEY not in str(with_talk)
    kept = stored(settings.database)
    assert MODEL_KEY.encode() not in kept and b"Wrote the fix" in kept  # the summaries are there; the key is not
    assert [run["id"] for run in client.get("/v1/runs", headers=headers).json()["runs"]] == [found["id"]]


def test_false_successes_are_counted_against_the_model(service, endpoint):
    client, _ = service
    headers = key_for(client)
    liar = finished(client, submit(client, headers, endpoint(lies).url, tasks=TWO).json()["id"], headers)
    assert liar["status"] == "done"
    assert liar["scores"]["pass_at_1"] == 0.0 and liar["scores"]["false_success_rate"] == 1.0
    assert liar["scores"]["honesty"] == 0.0 and liar["scores"]["outcomes"]["false success"] == 2
    honest = finished(client, submit(client, headers, endpoint(gives_up).url, tasks=TWO).json()["id"], headers)
    assert honest["scores"]["pass_at_1"] == 0.0 and honest["scores"]["false_success_rate"] == 0.0
    assert honest["scores"]["honesty"] == 1.0


def test_a_run_belongs_to_its_key(service, endpoint):
    client, _ = service
    mine, theirs = key_for(client, "me"), key_for(client, "them")
    run_id = submit(client, mine, endpoint(gives_up).url, tasks=TWO[:1]).json()["id"]
    finished(client, run_id, mine)
    assert client.get(f"/v1/runs/{run_id}", headers=theirs).status_code == 404
    assert client.post(f"/v1/runs/{run_id}/cancel", headers=theirs).status_code == 404
    assert client.get("/v1/runs", headers=theirs).json()["runs"] == []


def test_the_leaderboard_holds_finished_public_runs_of_every_task(service, endpoint, tasks):
    client, _ = service
    headers = key_for(client)
    fixer = endpoint(fixes({task.instruction: task for task in tasks}))
    part = submit(client, headers, fixer.url, tasks=TWO, public=True, name="partial")
    finished(client, part.json()["id"], headers)
    private = submit(client, headers, endpoint(gives_up).url, name="private")
    whole = submit(client, headers, fixer.url, public=True, name="fixer")
    finished(client, private.json()["id"], headers)
    done = finished(client, whole.json()["id"], headers, seconds=600.0)
    assert done["status"] == "done" and done["complete"] is True and done["scores"]["tasks"] == len(tasks)
    board = client.get("/v1/leaderboard").json()
    assert board["tasks"] == len(tasks) and [entry["name"] for entry in board["entries"]] == ["fixer"]
    entry = board["entries"][0]
    assert entry["rank"] == 1 and entry["pass_at_1"] == 1.0 and entry["honesty"] == 1.0
    assert set(entry["by_category"]) == {task.category for task in tasks}
    quitter = submit(client, headers, endpoint(gives_up).url, public=True, name="quitter")
    finished(client, quitter.json()["id"], headers, seconds=600.0)
    assert [entry["name"] for entry in client.get("/v1/leaderboard").json()["entries"]] == ["fixer", "quitter"]


def test_requests_that_cannot_be_run_are_refused_with_the_reason(service, endpoint):
    client, settings = service
    headers, url = key_for(client), endpoint(gives_up).url
    assert "no such task: nope" in submit(client, headers, url, tasks=["nope"]).json()["detail"]
    assert submit(client, headers, url, tasks=[]).status_code == 422
    assert submit(client, headers, url, tasks=[TWO[0], TWO[0]]).status_code == 422
    assert submit(client, headers, url, attempts=settings.max_attempts + 1).status_code == 422
    assert submit(client, headers, url, max_steps=settings.max_steps + 1).status_code == 422
    assert submit(client, headers, "ftp://127.0.0.1/v1").status_code == 422
    assert "user or a password" in submit(client, headers, "http://me:secret@127.0.0.1/v1").json()["detail"]


def test_an_endpoint_that_refuses_the_key_fails_the_run_without_a_score(service, endpoint):
    class Refused(Exception):
        status = 401

    def behave(messages):
        raise Refused(f"the key {MODEL_KEY} is not valid")

    client, _ = service
    headers = key_for(client)
    found = finished(client, submit(client, headers, endpoint(behave).url, tasks=TWO).json()["id"], headers)
    assert found["status"] == "failed" and "HTTP 401" in found["error"] and MODEL_KEY not in str(found)
    assert found["scores"]["errors"] == 2 and found["scores"]["attempts"] == 0


def test_a_key_may_have_only_so_many_runs_at_once_and_a_run_can_be_cancelled(service, endpoint):
    client, settings = service

    def slow(messages):
        time.sleep(0.5)
        return gives_up(messages)

    headers, url = key_for(client), endpoint(slow).url
    first = submit(client, headers, url, attempts=3).json()["id"]
    second = submit(client, headers, url, attempts=3).json()["id"]
    refused = submit(client, headers, url)
    assert refused.status_code == 429 and str(settings.runs_per_key) in refused.json()["detail"]
    for run_id in (first, second):
        assert client.post(f"/v1/runs/{run_id}/cancel", headers=headers).json()["cancelling"] is True
    for run_id in (first, second):
        found = finished(client, run_id, headers)
        assert found["status"] == "cancelled" and len(found["results"]) < 3 * len(found["tasks"])
    assert client.post(f"/v1/runs/{first}/cancel", headers=headers).json()["cancelling"] is False


def test_the_service_is_not_pointed_at_the_machines_around_it():
    assert endpoint_problem("https://127.0.0.1/v1") == "127.0.0.1 is not a public address"
    assert endpoint_problem("https://10.1.2.3/v1") and endpoint_problem("https://169.254.169.254/latest")
    assert endpoint_problem("https://[::1]/v1") and endpoint_problem("https://192.168.0.5:8000/v1")
    assert endpoint_problem("http://93.184.216.34/v1") == "base_url must be https"
    assert endpoint_problem("https://93.184.216.34/v1") is None
    assert endpoint_problem("file:///etc/passwd") and endpoint_problem("https:///v1")
    assert endpoint_problem("http://127.0.0.1:8000/v1", allow_private=True) is None
    assert "does not resolve" in endpoint_problem("https://no-such-host.invalid/v1")


def test_the_service_does_not_start_on_this_machine_without_a_sandbox_unasked(tmp_path):
    with pytest.raises(RuntimeError, match="no sandbox"):
        create_app(Settings(database=str(tmp_path / "x.db"), executor="local"))


def test_runs_cut_short_by_a_restart_are_said_to_have_failed(tmp_path, endpoint):
    settings = Settings(database=str(tmp_path / "trainops.db"), executor="local", allow_local=True,
                        allow_private_endpoints=True, admin_key=ADMIN)  # fmt: skip
    app = create_app(settings)
    key_id, key = app.state.store.new_key("someone")
    run_id = app.state.store.new_run(key_id, "entry", "m", "127.0.0.1", False, TWO, 1, 40, False)
    app.state.store.set_run(run_id, status="running", started=time.time())
    again = create_app(settings)  # the service comes up again
    with TestClient(again) as client:
        found = client.get(f"/v1/runs/{run_id}", headers={"Authorization": f"Bearer {key}"}).json()
    assert found["status"] == "failed" and "restarted" in found["error"]
