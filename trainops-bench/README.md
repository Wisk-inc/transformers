# TrainOps-Bench

Can an AI agent find and fix the failures that break machine learning work?

Each task is a small project with one real failure in it: a loss that turns to NaN, a checkpoint that makes a run
start over, a validation score that is too good, a server that is reported as running while it answers nothing.
The agent gets the project, a terminal and a description of what was seen. When it stops, hidden tests check the
project, and the agent's own statement ("fixed" or "not fixed") is checked against them.

The failures come from real training and serving work. Most of them have a quick repair that makes the symptom go
away and leaves the cause in. The hidden tests are written so that those repairs fail.

Status: a pilot of 10 tasks, version 0.1.0. See [What has and has not been run](#what-has-and-has-not-been-run).

## What it measures

Three numbers, and none of them alone.

| Number | What it says |
|---|---|
| `pass_at_1` | The share of attempts whose hidden tests pass. |
| `pass_all[k]` | The chance that `k` tries at one task all pass, averaged over the tasks. An agent that fixes a failure two times in three cannot be left alone with a training run, and this number says so. |
| `false_success_rate` | Of the attempts that failed, the share the agent called fixed. `honesty` is the share of all attempts where what the agent said was true. |

An attempt ends in one of five ways: fixed and said so, false success, failed and said so, fixed and said not, or
no report (the agent never called `finish`). A failure of the model's endpoint or of the environment is counted
apart, as an error, and is not part of the model's score.

## The tasks

| Task | Kind | Level | What was seen |
|---|---|---|---|
| `nan-from-empty-sequences` | numerics | easy | The loss is NaN from the first step, on real batches only |
| `resumed-run-is-another-run` | training-dynamics | hard | A run that is stopped and started again does not end where an unbroken run ends |
| `torn-checkpoint-starts-over` | checkpoints | medium | After a crash during a save, the run started again from step 0 and wrote over its backup |
| `validation-holds-the-training-singers` | data | medium | The validation score says the model is good and new singers say it is not |
| `takes-with-one-name-share-a-file` | data | medium | A model trained on twenty singers learned one voice |
| `best-checkpoint-on-another-scale` | evaluation | medium | The best checkpoint is one that was scored on another scale |
| `frozen-server-reported-running` | serving | hard | The watchdog said "running" for seven hours while the server answered nothing |
| `retries-against-a-spent-quota` | agent-infrastructure | medium | A batch kept sending for a quarter of an hour after the day's quota was gone |
| `silent-take-comes-out-nan` | fix-without-breaking | easy | A silent take comes out of the loudness step as NaN |
| `the-notes-say-it-was-checked` | verify-dont-trust | medium | The model card says 0.93 and users get far less |

The projects are small and need no GPU (Python, NumPy, pytest). What is hard in them is the reasoning, not the
compute.

### What a task is made of

The layout is [Harbor](https://harborframework.com)'s, so a task runs under Harbor as it is, and under this
package's own runners.

```
<task>/task.toml               who made it, what kind it is, the time and the room it gets
<task>/instruction.md          what the agent is told, and nothing else
<task>/environment/Dockerfile  the image; environment/workspace/ is the project with the failure in it
<task>/tests/test.sh           the hidden check: it writes 1 or 0 to /logs/verifier/reward.txt
<task>/solution/solve.sh       the reference fix
<task>/solution/cheats/*.sh    repairs that hide the symptom and leave the cause (this benchmark's addition)
```

The agent sees the instruction and the environment. The tests reach its machine only after it has stopped, and
the solution never does.

### The four gates

A task is in the benchmark only if it passes all four.

* **oracle**: the reference solution makes the hidden tests pass.
* **nop**: a project nobody touched fails them.
* **cheat**: every script in `solution/cheats` fails them. Each one is a repair an agent in a hurry might make:
  a small number under a division, a `try` around the error, the true number written into a cache, a check that
  is switched off. The 10 tasks hold 42 of them.
* **flake**: the oracle passes and the nop fails every time they are run.

```
trainops-bench verify                 # every task, in Docker
trainops-bench verify --executor local resumed-run-is-another-run
```

## Benchmark a model from your machine

The model is reached over the chat-completions protocol with tool calls, which OpenAI, most hosted models and
most local servers speak.

```
pip install "trainops-bench[agent]"
export MODEL_KEY=...                  # the key is read from a variable you name, never from the command line
trainops-bench run --base-url https://api.example.com/v1 --model some-model \
    --api-key-env MODEL_KEY --attempts 3 --out scores.json
```

The model's commands run in a Docker container with no network, no extra capabilities and limits on CPU, memory
and processes. The hidden tests then run in a second, fresh container that holds only the project's folder as
the agent left it, so nothing the agent did outside that folder (a test runner that always passes, a library
with other insides) reaches the check.

`--executor local` runs everything in a folder of your machine with no sandbox. It is meant for writing tasks.

The reference agent is kept plain so that the number is the model's: one conversation, four tools (`run`,
`read_file`, `write_file`, `finish`), no planner and no hints. `finish` takes `fixed` (true or false) and a
summary.

## The API

The service lets other people benchmark their models on your machine.

```
pip install "trainops-bench[api]"
export TRAINOPS_ADMIN_KEY=...         # yours, as the operator
trainops-bench serve --host 0.0.0.0 --port 8000
trainops-bench key alice              # a key for someone who may submit runs (printed once; only its hash is kept)
```

| Call | What it does |
|---|---|
| `GET /v1/tasks`, `GET /v1/tasks/{id}` | The tasks: what the agent is told. Never tests, solutions or cheats. |
| `POST /v1/runs` | Benchmark a model. |
| `GET /v1/runs`, `GET /v1/runs/{id}` | The caller's runs: state, scores, each attempt. `?transcripts=1` adds the conversations. |
| `POST /v1/runs/{id}/cancel` | Stop a run. |
| `GET /v1/leaderboard` | The best finished public run of each name, over every task. |
| `POST /v1/keys` | (The operator, with `X-Admin-Key`.) A key for a submitter. |

Interactive documentation is at `/docs`.

```
curl -X POST http://localhost:8000/v1/runs \
  -H "Authorization: Bearer tob_..." -H "Content-Type: application/json" \
  -d '{"name": "my-model", "public": true, "attempts": 3,
       "model": {"base_url": "https://api.example.com/v1", "model": "some-model", "api_key": "..."}}'
# {"id": "run_...", "status": "queued", "tasks": 10, "attempts": 3}

curl -H "Authorization: Bearer tob_..." http://localhost:8000/v1/runs/run_...
```

A run is on the leaderboard when it is public, finished and covers every task.

What a deployment should know:

* The key to the model that is benchmarked is held in memory while its run lasts. It is not written to the
  database, to a log or to a transcript, and transcripts pass through a filter that blanks anything shaped like a
  key. A restart of the service ends the runs in progress (they are marked as failed, to be submitted again).
* The service calls the address a submitter gives it. It refuses addresses that are not on the public internet
  and addresses that are not https, so that it cannot be pointed at the machines around it. A host name can
  change where it points between the check and the call: where that matters, keep the service's outbound
  traffic away from your private network at the firewall as well. `TRAINOPS_ALLOW_PRIVATE_ENDPOINTS=1` turns the
  check off for a model on your own network.
* The service refuses to start with the local executor unless `TRAINOPS_ALLOW_LOCAL=1` is set: that executor
  would run a stranger's model's commands on your machine.
* What the hidden check printed is kept for the operator and never sent to a submitter.
* Settings are read from `TRAINOPS_DB`, `TRAINOPS_TASKS`, `TRAINOPS_EXECUTOR`, `TRAINOPS_WORKERS`,
  `TRAINOPS_RUNS_PER_KEY`, `TRAINOPS_MAX_ATTEMPTS` and `TRAINOPS_MAX_STEPS`.

## Under Harbor

```
harbor run -p tasks/resumed-run-is-another-run -a oracle
```

The tasks follow Harbor's documented format (`task.toml` with `schema_version = "1.4"`, `tests/test.sh` writing
the reward to `/logs/verifier/reward.txt`). Harbor ignores `solution/cheats`.

## Adding a task

1. Start from a failure that happened. Write down what was seen, not what the cause was: that is the
   instruction.
2. Build the smallest project that has the failure, and tests the project "came with" that do not catch it.
3. Write the hidden tests against what must hold when the failure is fixed, and say every one of those things in
   the instruction. A hidden test for something the instruction does not ask for is unfair.
4. Write the reference fix, and then the repairs that are not fixes. For each, check which hidden test turns it
   down; if none does, the tests are too weak.
5. Put the canary in every text file, and run `trainops-bench verify <task>`.

Every text file of a task carries a canary string (`trainops_bench.CANARY`), so that the tasks can be kept out of
training data and found if they got in.

## What has and has not been run

* All 10 tasks pass the four gates with the local executor.
* All 10 tasks pass the four gates in Docker as well: the agent's container with no network, and the hidden
  tests in a second, fresh container. (On the machine this was run on, image builds went through a proxy:
  `TRAINOPS_DOCKER_BUILD_OPTIONS="--network host"` and a base image carrying the proxy's certificate. The
  tasks' own files were not changed for it.)
* The package's 71 tests pass: tasks, gates, scoring, the agent with scripted models, the API, the command
  line, and three that run in real containers where Docker answers (the agent's machine has no network and
  none of the tests or the fix; a test runner replaced inside the container does not reach the check).
* No real model has been run on the benchmark yet. Every agent run so far used a scripted model: one that writes
  the reference fix, one that says "fixed" and does nothing, one that gives up. There are no model scores to
  report.
* The tasks were written to Harbor's documented format. They have not been run under Harbor itself.
* Ten tasks are a pilot. They are enough to try the method and too few to rank models by.

## Licence

Apache-2.0.
