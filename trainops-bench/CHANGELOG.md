# Changes

## 0.1.1 (12 December 2026): the first public release

- A task file that the parent repository's `.gitignore` had kept out of git is back
  (`best-checkpoint-on-another-scale` ships `runs/voice/history.json`). Without it the task failed its oracle
  gate on a fresh checkout. All 10 tasks pass the four gates in Docker again.
- `trainops-bench run` records what the endpoint reports it used (tokens, and the cost where it reports one),
  can stop at a cost limit (`--max-cost`) and passes more fields with each request (`--extra`).
- The tasks as a Hugging Face dataset (`scripts/export_hf.py`), and the scripted control systems
  (`scripts/control_baselines.py`) with their results in `baselines/`.

## 0.1.0 (6 December 2026)

- The pilot: ten tasks in the Harbor layout, the four gates, the reference agent, scoring and the HTTP service.
  Not released.
