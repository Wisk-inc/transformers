# TrainOps-Bench: where the tasks come from

TrainOps-Bench tests whether an AI agent can find and fix the failures that break machine learning work in real
life: crashes, silent failures, wasted GPU hours, and results that look right but are not. Tasks use the Harbor
format (an instruction, a Docker image, hidden tests, a reference solution, a time limit) and run on a CPU in
minutes.

This file lists every CorX Labs project checked on 5 December 2026 as a source of real failures, what each one
holds, and roughly how many tasks it could give. Counts are candidates; after each task is built and verified,
expect about two thirds of them to survive.

## Summary

| Source | Where | Gold? | Candidates | Best material |
|---|---|---|---|---|
| TriStream (helix-lm) | `Wisk-inc/transformers`, `helix-lm/` | Yes, the richest | 50-70 | 125 review tests pinning verified bugs; failures from two paid B300 runs |
| Automa | `Wisk-inc/paperclip`, branch `claude/automa-android-apk-uiimmy` | Yes | 40-70 | ~60 fix commits, ~75 bug-hunt findings, a 16-area audit, fixes that broke something else |
| Bantam | `Wisk-inc/AboxRebuildcode`, branch `ccr-7311f534-ijbzpp`; PyPI `bantamtrain` | Yes | 30-50 | ~70 fix and review commits, 10 adversarial-review result files, results corrected in 0.3 |
| CorX Labs site: chat and model servers | `Wisk-inc/Jrjdjd`, branch `claude/corx-labs-website-seo-hcasc6` | Partly | 15-25 | Model serving bugs, GPU and driver bugs |
| NatureV1 | `Wisk-inc/transformers`, `natureweather/` | Yes | 10-20 | A whole-stack bug audit, red-team fixes, a mixed-precision bug |
| Pluvium | `Wisk-inc/transformers`, `pluvium/` | Yes | 10-20 | `FAILURE_MODES.md`, `WHAT_DID_NOT_WORK.md`, live-run faults |
| Cornia | `Wisk-inc/Cornia` | Small | 4-6 | Three very well explained bugs and a race-condition test |
| Pinxit, iHELIX, nanofold | `helix-lm/`, `ihelix/`, `Wisk-inc/aimet` | Small | 5-11 | A few fixes each |
| Anansi, CorX5.5, HELIX-23B plan | `helix-lm/` | No | 0-2 | Plans and honest results, but no bug history |
| Unweave (JS deobfuscator), Seedance, Recretor | `Wisk-inc/Code`, `Wisk-inc/Wan2.1`, `Wisk-inc/Recretor` | No | 0 | Too little history, or off-topic |
| **Total** | | | **~165-270** | **~110-180 strong tasks after checking** |

Not found anywhere reachable: a quant trading project. If it exists, its typical bugs (look-ahead bias, leakage
across time, survivorship bias, missing fees) would make a strong "backtest integrity" category.

## What is in each source

### TriStream (helix-lm): training at scale, audio

- 125 review tests in `helix-lm/tests/test_review_*.py`, from the 7-agent hunt (2.8.1), the 18-agent review before
  the paid run (2.9.2) and the reviews of 2.9.3 to 2.9.6. Most fail on the old code and pass on the fix: the shape a
  task needs.
- Causes and fixes written up in `helix-lm/docs/TRISTREAM.md` sections 15 to 22, and in `TRISTREAM_HANDOVER.md`.
- Examples: a fully masked attention row giving NaN on the first GPU step; a singer adversary (gradient reversal)
  that ran away and wrecked the score; bf16 breaking the quantizer; a dryness check that rejected 45 of 48 real
  takes; the Hub's storage filling so pushes stopped silently; a failed listing read as an empty repo; content units
  without a fingerprint; a score whose scale changed so best.pt could never be beaten; the WavLM judge silently
  falling back; a song swap that moved the whole melody an octave and put the lead 7 dB low.

### Automa: agent infrastructure on a phone

- Built on Paperclip (MIT, Paperclip AI): keep their licence and credit them. Only the 283 commits on the Automa
  branch are Automa's.
- Detailed release notes for 1.9.9 to 1.9.21 on corx-labs.com/automa with cause, fix and how it was checked;
  `doc/AUTOMA-SECURITY.md` (threat model); `doc/plans/2026-10-14-release-survey.md` (full error check of 1.4.3);
  "fake phone" tests that run the real scripts.
- Patterns: trusting stale state (a frozen server taken as running, three versions in a row); the wrong error class
  (a daily limit read as "busy", a full disk read as a dropped connection, "Failed to fetch" for everything);
  retries that make it worse (a database copy per retry, hammering a rate limit); missing timeouts; a hidden prompt
  where Enter meant no; Android killing background processes; silent model swaps; a lost signing key.
- Fixes that broke something else: "Fix the remaining ... bugs" chains, "three problems found reviewing 1.9.12",
  28 commits touching more than 30 files, "49 fixes" in one commit. This is the basis of a "fix without breaking"
  category, where hidden tests check both that the bug is gone and that nothing else broke.

### Bantam: results that look right but are not

- 232 commits, ~70 fixes and reviews; `bantam/CHANGELOG.md`; adversarial-review results in
  `bantam/results/upgrades04/*_review.json`.
- Results bugs corrected in 0.3: packed fine-tuning examples could see each other; held-out examples packed into
  shared windows; "Muon" LoRA runs that were really 8-bit AdamW; published models scored in the wrong text format
  (favouring Bantam by 25 to 37 nats a story); GB and GiB mixed (2.6x was 1.9x); "1 epoch" that was not a full epoch.
- Review findings in 0.4: weights exported before a growth step were the shallow model; a compressor could replace
  its own reference; the gradient-norm order differed from PyTorch's; stale numbers in the docs.
- Disclosed measurement gaps: optimizer compute not charged to the budget; a comparison that changed two things at
  once; a weather run with no held-out year.

### CorX Labs site: model serving and GPUs

- 204 commits, ~42 fixes; the SEO and website fixes are not useful.
- Useful: generation crashing on every request (static cache and `torch.compile`); "[Generation Error]" on every
  reply (streamer timeout and prompt size); a loading loop that hung; the TriStream server on Blackwell GPUs; a loader
  that assumed files a weights-only repo lacks; "No GPU backend" on a box with the NVIDIA Vulkan driver; an
  empty-checkout clone breaking the CUDA build; five voice-studio bugs found only on the real code paths; a chat UI
  fighting itself; a model refusing instead of calling its search tool; a scan loop that visited no sites.
- The server code's comments on the chat documentation page describe more: a re-run cell colliding with the old
  server on its port (`[Errno 98]`), and a repo script's `sys.exit()` killing the API while the model loaded.

### NatureV1: weather and hurricanes

- 86 commits: a bug audit of the whole stack (0.8.0, 11 findings), red-team fixes (0.11), bf16 written into a
  float32 buffer (0.8.1, shared with iHELIX), a status race in the launcher (0.8.5), "fail loudly instead of
  answering wrongly" (0.6.0).
- Forecast-specific failures (track and intensity error, leakage when splitting by storm instead of season) that
  almost no benchmark has. Tasks need tiny synthetic grids, not real ERA5.

### Pluvium: rain forecasting

- 47 commits; `docs/FAILURE_MODES.md`; `docs/WHAT_DID_NOT_WORK.md`, whose lesson is that choices that looked right on
  a small or already-seen sample failed on new data, and that two faults went through both benchmarks and were found
  in one afternoon of running live.
- Fixes from the wide check before the GPU run (0.5.7) and audit fixes (0.16); from this repo's history: the late
  satellite rain record, the Hub refusal, GPU training that never started from the cells, record storms shrunk by
  calibration.

### Cornia: an agent app

- `Wisk-inc/Cornia`, one real fix commit: replayed turns referencing messages a stateless backend never stored (two
  fixes needed); an infinite render loop from an effect keyed on a new array each render; a bare "Forbidden" for
  image access gated by plan; and a usage limit tested under 30 parallel requests against 20 allowed.
- Note: Cornia runs models through users' own ChatGPT logins and sells plans on top. Check OpenAI's terms before
  launching it.

### Small or none

- Pinxit: 27 commits, its findings mostly inside the helix-lm review tests. iHELIX: 7 commits. nanofold: 4 commits
  on a fork of Qualcomm's AIMET (check AIMET's licence and credit it).
- Anansi: 2 commits; honest toy results (the plain transformer was ahead at 100 steps) and a list of what is
  unproven. Useful in the paper, not as tasks. CorX5.5 and the HELIX-23B plan: plans only.
- Unweave, Seedance (on Wan2.1), Recretor: too little history or off-topic. Unweave's design (every pass proves
  itself or rolls back, and the original is returned untouched when nothing verifies) is a principle worth keeping.

## Categories

| Category | Main sources |
|---|---|
| Numerics and precision | TriStream, NatureV1, iHELIX |
| Training dynamics | TriStream, Bantam |
| Checkpoints and resume | TriStream, Bantam |
| Data pipelines and leakage | TriStream, Bantam, Pluvium, NatureV1 |
| Evaluation and results integrity | Bantam, TriStream, Pluvium |
| Model serving and GPUs | CorX Labs site, TriStream |
| Agent infrastructure | Automa, Cornia, CorX Labs site |
| Fix without breaking | Automa (fix chains), TriStream |
| Verify, don't trust (claims and logs that are false) | TriStream, Automa, Bantam |

## Why it is valuable

1. Every failure happened, and cost real time or money.
2. Causes, fixes and checks are already written down, often with a test that fails on the bug: the most expensive
   part of building a task is done.
3. It covers what other benchmarks do not: silent failures, wrong results, fixes that break other things, and
   infrastructure on real hardware.
4. Many bugs were made or missed by frontier coding agents (Opus 5, Opus 5.5, Fable 5.2): direct evidence of the gap
   the benchmark measures.
5. The same patterns repeat across language, audio, weather, a phone app and a training toolkit: stale state, wrong
   error labels, silent fallbacks, retries that make it worse, comparisons on two scales. That is the paper's main
   claim, backed by evidence from five unrelated projects.

## Rules for building the tasks

- Rewrite each bug in fresh code for the public set: every source here is public, and future models may have read
  it. Keep the closest copies in a private held-out set.
- Every task: the reference solution passes, the broken version fails, disabling the feature or the test fails,
  and the result is the same on every run.
- CPU only, minutes per task; tiny synthetic data for weather and audio.
- No tokens, private repos, personal data or copyrighted audio. Credit upstream projects (Paperclip, AIMET) and keep
  their licences.
- Describe the failure, not who made it.
