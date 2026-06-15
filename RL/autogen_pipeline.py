#!/usr/bin/env python3
"""Build repair RL rollout records from SWE-style evaluation artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


DEFAULT_ROLLOUTS = "rollouts.jsonl"
DEFAULT_MANIFEST = "reward_manifest.jsonl"
DEFAULT_SUMMARY = "dataset_summary.json"


@dataclass(frozen=True)
class IssueRecord:
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str


@dataclass(frozen=True)
class PatchRecord:
    instance_id: str
    model_patch: str
    normalized_patch: str
    source: dict[str, Any]


@dataclass(frozen=True)
class RewardSignals:
    has_patch: bool
    regression_failures: list[str]
    reproduction_passed: bool | None

    @property
    def score(self) -> float:
        if not self.has_patch:
            return -1.0

        score = 1.0
        if not self.regression_failures:
            score += 2.0
        else:
            score -= min(len(self.regression_failures), 3) * 0.5

        if self.reproduction_passed is True:
            score += 2.0
        elif self.reproduction_passed is False:
            score -= 1.0

        return score


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL row") from exc
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def load_issues(path: Path) -> dict[str, IssueRecord]:
    issues: dict[str, IssueRecord] = {}
    for row in read_jsonl(path):
        instance_id = require_str(row, "instance_id", path)
        issues[instance_id] = IssueRecord(
            instance_id=instance_id,
            repo=require_str(row, "repo", path),
            base_commit=require_str(row, "base_commit", path),
            problem_statement=require_str(row, "problem_statement", path),
        )
    return issues


def load_patches(path: Path) -> list[PatchRecord]:
    patches: list[PatchRecord] = []
    for row in read_jsonl(path):
        model_patch = row.get("model_patch", row.get("patch", ""))
        if not isinstance(model_patch, str):
            raise ValueError(f"{path}: model_patch/patch must be a string")
        normalized_patch = row.get("normalized_patch") or model_patch
        if not isinstance(normalized_patch, str):
            raise ValueError(f"{path}: normalized_patch must be a string")
        patches.append(
            PatchRecord(
                instance_id=require_str(row, "instance_id", path),
                model_patch=model_patch,
                normalized_patch=normalized_patch,
                source=row,
            )
        )
    return patches


def load_optional_rows(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    return {require_str(row, "instance_id", path): row for row in read_jsonl(path)}


def require_str(row: dict[str, Any], key: str, path: Path) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path}: missing required string field {key!r}")
    return value


def reward_signals(
    patch: PatchRecord,
    regression_rows: dict[str, dict[str, Any]],
    reproduction_rows: dict[str, dict[str, Any]],
) -> RewardSignals:
    regression = regression_rows.get(patch.instance_id, {}).get("regression", [])
    if regression is None:
        regression = []
    if not isinstance(regression, list):
        raise ValueError("regression field must be a list when present")

    reproduction_value = reproduction_rows.get(patch.instance_id, {}).get("reproduction")
    if reproduction_value is not None and not isinstance(reproduction_value, bool):
        raise ValueError("reproduction field must be a boolean when present")

    return RewardSignals(
        has_patch=bool(patch.model_patch.strip()),
        regression_failures=[str(item) for item in regression],
        reproduction_passed=reproduction_value,
    )


def patch_id(patch: PatchRecord) -> str:
    digest = hashlib.sha256()
    digest.update(patch.instance_id.encode("utf-8"))
    digest.update(b"\0")
    digest.update(patch.normalized_patch.encode("utf-8"))
    return digest.hexdigest()[:16]


def build_records(
    issues: dict[str, IssueRecord],
    patches: list[PatchRecord],
    regression_rows: dict[str, dict[str, Any]],
    reproduction_rows: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rollouts: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []

    for patch in patches:
        issue = issues.get(patch.instance_id)
        if issue is None:
            raise ValueError(f"patch references unknown instance_id {patch.instance_id!r}")

        signals = reward_signals(patch, regression_rows, reproduction_rows)
        current_patch_id = patch_id(patch)
        prompt = (
            "Resolve the following software issue with a minimal git diff.\n\n"
            f"Repository: {issue.repo}\n"
            f"Base commit: {issue.base_commit}\n\n"
            f"{issue.problem_statement}"
        )

        rollouts.append(
            {
                "ability": "repair",
                "data_source": "swe_swiss_autogen",
                "extra_info": {
                    "base_commit": issue.base_commit,
                    "instance_id": issue.instance_id,
                    "patch_id": current_patch_id,
                    "regression_failure_count": len(signals.regression_failures),
                    "reproduction_passed": signals.reproduction_passed,
                },
                "prompt": [{"role": "user", "content": prompt}],
                "response": patch.model_patch,
                "reward_model": {
                    "ground_truth": {
                        "instance_id": issue.instance_id,
                        "patch_id": current_patch_id,
                        "repo": issue.repo,
                    },
                    "score": signals.score,
                    "style": "rule",
                },
            }
        )

        manifest.append(
            {
                "base_commit": issue.base_commit,
                "instance_id": issue.instance_id,
                "model_patch": patch.model_patch,
                "normalized_patch": patch.normalized_patch,
                "patch_id": current_patch_id,
                "regression_failures": signals.regression_failures,
                "repo": issue.repo,
                "reproduction_passed": signals.reproduction_passed,
                "reward_score": signals.score,
            }
        )

    return rollouts, manifest


def filter_records(
    rollouts: list[dict[str, Any]],
    manifest: list[dict[str, Any]],
    *,
    deduplicate: bool,
    min_score: float | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kept_rollouts: list[dict[str, Any]] = []
    kept_manifest: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for rollout, row in zip(rollouts, manifest):
        if min_score is not None and row["reward_score"] < min_score:
            continue

        dedupe_key = (row["instance_id"], row["normalized_patch"])
        if deduplicate and dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        kept_rollouts.append(rollout)
        kept_manifest.append(row)

    return kept_rollouts, kept_manifest


def build_summary(manifest: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [float(row["reward_score"]) for row in manifest]
    return {
        "candidate_patches": len(manifest),
        "clean_regression_candidates": sum(
            1 for row in manifest if not row["regression_failures"]
        ),
        "instances": len({row["instance_id"] for row in manifest}),
        "max_reward_score": max(scores) if scores else None,
        "mean_reward_score": sum(scores) / len(scores) if scores else None,
        "min_reward_score": min(scores) if scores else None,
        "reproduction_passed_candidates": sum(
            1 for row in manifest if row["reproduction_passed"] is True
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert SWE-style issue, patch, and test-result JSONL into RL rollout records."
    )
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--patches", type=Path, required=True)
    parser.add_argument("--regression", type=Path)
    parser.add_argument("--reproduction", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--deduplicate", action="store_true")
    parser.add_argument("--min-score", type=float)
    parser.add_argument("--rollouts-name", default=DEFAULT_ROLLOUTS)
    parser.add_argument("--manifest-name", default=DEFAULT_MANIFEST)
    parser.add_argument("--summary-name", default=DEFAULT_SUMMARY)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    issues = load_issues(args.instances)
    patches = load_patches(args.patches)
    regression_rows = load_optional_rows(args.regression)
    reproduction_rows = load_optional_rows(args.reproduction)

    rollouts, manifest = build_records(issues, patches, regression_rows, reproduction_rows)
    rollouts, manifest = filter_records(
        rollouts,
        manifest,
        deduplicate=args.deduplicate,
        min_score=args.min_score,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = args.out_dir / args.rollouts_name
    manifest_path = args.out_dir / args.manifest_name
    summary_path = args.out_dir / args.summary_name
    write_jsonl(rollouts_path, rollouts)
    write_jsonl(manifest_path, manifest)
    summary_path.write_text(
        json.dumps(build_summary(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(f"wrote {len(rollouts)} rollout records to {rollouts_path}")
    print(f"wrote {len(manifest)} reward manifest rows to {manifest_path}")
    print(f"wrote dataset summary to {summary_path}")


if __name__ == "__main__":
    main()
