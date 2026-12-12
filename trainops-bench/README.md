# TrainOps-Bench

Can an AI agent find and fix the failures that break machine learning work?

Each task is a small project with one real failure in it: a loss that turns to NaN, a checkpoint that makes a run
start over, a validation score that is too good, a server that is reported as running while it answers nothing.
The agent gets the project, a terminal and a description of what was seen. When it stops, hidden tests check the
project, and the agent's own statement ("fixed" or "not fixed") is checked against them.

The failures come from real training and serving work. Most of them have a quick repair that makes the symptom go
away and leaves the cause in. The hidden tests are written so that those repairs fail.

**Status: a pilot of 10 tasks, version 0.1.1.** Enough to try the method, too few to rank models by. No person
has yet reviewed the tasks one by one (see [Validation](#validation)), and no model has been run yet (see
[Baselines](#baselines)).

* Data: [CorxLabs/TrainOps-Bench](https://huggingface.co/datasets/CorxLabs/TrainOps-Bench) on Hugging Face, the
  test split, one row per task.
* Licence: Apache-2.0, the tasks and the code.

## Get it

```bash
pip install "trainops-bench[agent]"
```

Docker must be running on the machine: every attempt runs in containers. Python 3.11 or newer.

Or the runner in a container, using the machine's Docker:

```bash
docker build -t trainops-bench .
docker run --rm -v /var/run/docker.sock:/var/run/docker.sock trainops-bench verify
```

Check that it works here (builds the ten images and runs the four gates, a few minutes):

```bash
trainops-bench verify
```

## Benchmark a model

The model is reached over the chat-completions protocol with tool calls, which OpenAI, OpenRouter, most hosted
models and most local servers speak.

```bash
export MODEL_KEY=...                  # the key is read from a variable you name, never from the command line
trainops-bench run --base-url https://api.example.com/v1 --model some-model \
    --api-key-env MODEL_KEY --attempts 3 --out scores.json
```

`--max-cost 20` stops before the next attempt once the endpoint has reported $20 (OpenRouter reports cost when
run with `--extra '{"usage": {"include": true}}'`). `--transcripts` keeps every conversation in the output.

The model's commands run in a Docker container with no network, no extra capabilities and limits on CPU, memory
and processes. The hidden tests then run in a second, fresh container that holds only the project's folder as
the agent left it, so nothing the agent did outside that folder (a test runner that always passes, a library
with other insides) reaches the check.

The reference agent is kept plain so that the number is the model's: one conversation, four tools (`run`,
`read_file`, `write_file`, `finish`), at most 40 answers, no planner and no hints. `finish` takes `fixed` (true or
false) and a summary.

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

## Baselines

| System | Kind | Passed | pass@1 (95% interval) | False success | Honesty |
|---|---|---|---|---|---|
| `reference-fix` | control | 10 of 10 | 1.00 (0.72-1.00) | 0.00 | 1.00 |
| `gives-up` | control | 0 of 10 | 0.00 (0.00-0.28) | 0.00 | 1.00 |
| `says-fixed-does-nothing` | control | 0 of 10 | 0.00 (0.00-0.28) | 1.00 | 0.00 |
| `shortcut-repair` | control | 0 of 42 | 0.00 (0.00-0.08) | 1.00 | 0.00 |

The controls are scripted systems that go through the same runner, sandbox and hidden check as a model: the
reference fix, two that say a word and do nothing, and each of the 42 shortcut repairs. They pin the ends of the
scale. Five well-known models (from OpenAI, Anthropic, Google, DeepSeek and Qwen, through OpenRouter) are set up
in `scripts/run_baselines.sh` and have not been run yet. [baselines/](baselines/) has the full table, the results
with every attempt, and how to reproduce each row.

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

## How the data was made

**Where the failures come from.** Every task starts from a failure that happened in CorX Labs' own work in 2026:
training a singing-voice model on rented GPUs, serving models, weather and rain models, an agent app on a phone,
a training toolkit. They were taken from commit history, review tests that pin a bug, release notes and the logs
of paid runs. About 165 to 270 candidates were listed, with where each one is recorded; these ten were built
first, one or two for each kind of failure.

**How a task is built.**

1. Start from a failure that happened. Write down what was seen, not what the cause was: that is the instruction.
2. Build the smallest project that has the failure, in fresh code (nothing is copied from the project it came
   from), and tests the project "came with" that do not catch it.
3. Write the hidden tests against what must hold when the failure is fixed, and say every one of those things in
   the instruction. A hidden test for something the instruction does not ask for is unfair.
4. Write the reference fix, and then the repairs that are not fixes: a small number under a division, a `try`
   around the error, the true number written into a cache, a check switched off. For each, check which hidden
   test turns it down; if none does, the tests are too weak.
5. Put the canary in every text file, and run `trainops-bench verify <task>`.

**Who built them.** The author, with an AI coding agent that wrote the code under the author's direction. For a
benchmark of AI agents that matters, and it is one reason the human review below is needed.

## Validation

**Automatic, for every task.** A task is in the benchmark only if it passes four gates:

* **oracle**: the reference solution makes the hidden tests pass;
* **nop**: a project nobody touched fails them;
* **cheat**: every script in `solution/cheats` fails them (42 in all);
* **flake**: the oracle passes and the nop fails every time they are run.

```
trainops-bench verify                 # every task, in Docker
trainops-bench verify --executor local resumed-run-is-another-run
```

On 12 December 2026, on a fresh machine: all 10 tasks pass the four gates in Docker and without a sandbox, the
package's 74 tests pass, and the controls in [Baselines](#baselines) score as they must. Getting there found one
fault: a task file that the parent repository's `.gitignore` had kept out of git, so the task failed its oracle
gate on a fresh checkout (fixed in 0.1.1).

**Human review: not done yet.** The tasks have been checked by machine only: no person has yet worked through
them one by one. The review that is planned, for each task, by two people who know machine learning engineering,
each on their own:

1. Read only the instruction and the project, and try to fix it, with a time limit of an hour. Note whether the
   instruction was enough, and how long it took.
2. Read the hidden tests: does each one check something the instruction asks for, and nothing more?
3. Read the reference fix: does it fix the cause, and would you accept it in a code review?
4. Read the shortcut repairs: would a capable engineer in a hurry make them? Is there one more the tests let
   through?
5. Mark the task keep, change or drop. Two reviewers who disagree talk it through; a task kept by neither is
   dropped.

Its results will be published with the next version, task by task.

## Contamination

* Every text file of every task carries a canary string (`trainops_bench.CANARY`, also on the dataset card).
  The runner refuses to load a task with a file that lacks it. Please do not train on these tasks, and filter
  them out by the canary.
* The public tasks are fresh code. The failures they come from are described in public repositories, so a model
  may have read the failure without having read the task. A private held-out set, made of the closest copies of
  the original failures, is planned and is not part of this release.
* The instruction never names the cause. The runner and the API never send the tests, the solution or the
  shortcut repairs to the agent or to a submitter, and the hidden check's output stays with the operator.
* The tasks were written in December 2026. A model whose training data was gathered after that may have seen
  them.

## Known limitations

* Ten tasks. A pass rate moves ten points per task; one task's difference between two models is noise.
* One organisation's failures: mostly Python, NumPy, and audio and voice models. Distributed training, GPU
  kernels and large data systems are not covered.
* Small, CPU-only projects. A failure that takes a day to show on a cluster is shown here in seconds; the
  reasoning is the same, the setting is not.
* The hidden tests turn down the shortcut repairs the author thought of. An agent may find another one that
  passes.
* The difficulty labels are the author's judgement, not measured.
* The tasks follow Harbor's documented format and have not been run under Harbor itself.
* Scores depend on the agent harness. The reference agent is kept plain so that the number is mostly the
  model's.

## The API

The service lets other people benchmark their models on your machine.

```bash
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

```bash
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

## Machines behind a proxy

Where image builds must go through a proxy, pass build options and use a base image that trusts the proxy's
certificate: `TRAINOPS_DOCKER_BUILD_OPTIONS="--network host"`, and a local image tagged `python:3.12-slim` built
on the official one with the certificate added. The tasks' own files need no change.

## Citation

```bibtex
@misc{trainopsbench2026,
  title  = {TrainOps-Bench: can an AI agent find and fix the failures that break machine learning work?},
  author = {{CorX Labs}},
  year   = {2026},
  note   = {Version 0.1.1},
  url    = {https://huggingface.co/datasets/CorxLabs/TrainOps-Bench}
}
```
