#!/usr/bin/env bash
# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
# The model baselines: each model through OpenRouter, every task ATTEMPTS times, in the Docker sandbox, with every
# conversation kept. Then the table in baselines/README.md is written again from the results.
#
#   export OPENROUTER_API_KEY=...        # https://openrouter.ai/keys
#   bash scripts/run_baselines.sh                                   # the models below
#   bash scripts/run_baselines.sh deepseek/deepseek-v4.1-flash      # or the ones you name
#
# ATTEMPTS (default 3) and MAX_COST (US dollars per model, default 30: the run stops before the next attempt once
# OpenRouter has reported that much) can be set in the environment.
set -euo pipefail
cd "$(dirname "$0")/.."

ATTEMPTS="${ATTEMPTS:-3}"
MAX_COST="${MAX_COST:-30}"
if [ "$#" -gt 0 ]; then
  MODELS=("$@")
else
  MODELS=(
    openai/gpt-6.3-astra
    anthropic/claude-opus-5.5
    google/gemini-4-neon
    deepseek/deepseek-v4.1-flash
    qwen/qwen4-max
  )
fi

if [ -z "${OPENROUTER_API_KEY:-}" ]; then
  echo "OPENROUTER_API_KEY is empty: make a key at https://openrouter.ai/keys and export it" >&2
  exit 1
fi
mkdir -p baselines/results
for model in "${MODELS[@]}"; do
  out="baselines/results/$(echo "$model" | tr '/:' '__').json"
  echo "== $model -> $out"
  trainops-bench run --base-url https://openrouter.ai/api/v1 --model "$model" --api-key-env OPENROUTER_API_KEY \
    --attempts "$ATTEMPTS" --max-cost "$MAX_COST" --extra '{"usage": {"include": true}}' --transcripts \
    --out "$out"
done
python scripts/baseline_table.py --write baselines/README.md
