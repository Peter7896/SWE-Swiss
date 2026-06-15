# Reinforcement Learning Auto-Generation Pipeline

This directory contains a small, dependency-free entrypoint for converting
SWE-style issue records plus Agentless-style patch/test outputs into repair RL
rollout records.

The goal is to bridge the repository's existing evaluation artifacts with a
training-ready data shape:

- issue metadata from SWE-bench/SWE-Gym/SWE-smith style JSONL rows
- candidate patches from Agentless `output_*_processed.jsonl`
- regression test outcomes from `output_*_regression_test_results.jsonl`
- reproduction test outcomes from `output_*_reproduction_test_results.jsonl`
- rollout and reward-manifest JSONL files for downstream RL training jobs

## Quick Start

Run the fixture pipeline:

```bash
python RL/autogen_pipeline.py \
  --instances RL/tests/fixtures/instances.jsonl \
  --patches RL/tests/fixtures/patches.jsonl \
  --regression RL/tests/fixtures/regression.jsonl \
  --reproduction RL/tests/fixtures/reproduction.jsonl \
  --out-dir /tmp/swe-swiss-rl \
  --deduplicate \
  --min-score 1
```

This writes:

- `rollouts.jsonl`: prompt/response/reward records
- `reward_manifest.jsonl`: patch-level reward inputs and verifier metadata
- `dataset_summary.json`: counts and reward-quality summary

Run the local tests:

```bash
python -m unittest discover RL/tests
```

## Inputs

`--instances` expects one JSON object per issue with at least:

- `instance_id`
- `repo`
- `base_commit`
- `problem_statement`

`--patches` accepts Agentless processed rows with:

- `instance_id`
- `model_patch` or `patch`
- optional `normalized_patch`

`--regression` is optional and uses the Agentless convention where
`regression` is the list of passing-in-base tests that failed after applying the
candidate patch.

`--reproduction` is optional and uses a boolean `reproduction` field when
available.

## Outputs

`rollouts.jsonl` keeps the model-facing training shape compact. Each row
contains the issue prompt, candidate patch response, rule-derived reward
signals, and enough provenance to connect back to the verifier.

`reward_manifest.jsonl` keeps the verifier-facing shape explicit. Each row
contains the candidate patch, base commit, regression failures, reproduction
status, and a normalized reward score.

The two files intentionally separate model training records from verifier
metadata so a downstream RL runner can stream rollouts without losing the
execution evidence needed for audit and reranking.

Use `--deduplicate` to keep the first candidate for each
`(instance_id, normalized_patch)` pair. Use `--min-score` to filter out empty or
known-bad candidates before writing the training stream.
