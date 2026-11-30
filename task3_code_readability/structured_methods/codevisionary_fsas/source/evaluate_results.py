# SPDX-License-Identifier: MIT
"""Evaluate CodeVisionary FSAS CoReEval readability outputs with CoReEval-style metrics."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean

import pandas as pd


DEFAULT_OUTPUT_ROOT = Path("codevisionary_judge/coreeval_results")
MODEL_DIR_NAME = "CODEVISIONARY_FSAS_GPT5.4MINI"


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate and evaluate CodeVisionary CoReEval readability outputs.")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Root containing CodeVisionary CoReEval outputs.")
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--iterations", type=int, default=5)
    return parser.parse_args()


def classify_likert(score: float) -> str:
    if score < 2.5:
        return "unreadable"
    if score < 3.5:
        return "neutral"
    return "readable"


def parse_snippet_and_iteration(path: Path) -> tuple[int, int]:
    match = re.search(r"snippet_id-(\d+)_output-it-(\d+)\.json$", path.name)
    if not match:
        raise ValueError(f"Unexpected output filename: {path.name}")
    return int(match.group(1)), int(match.group(2))


def load_rows(output_root: Path, top_p: float, temperature: float, iterations: int) -> list[dict]:
    rows = []
    for code_type in ["code", "test"]:
        for iteration in range(1, iterations + 1):
            directory = (
                output_root
                / "Scalabrino"
                / "java"
                / code_type
                / MODEL_DIR_NAME
                / "ZSL"
                / str(top_p)
                / str(temperature)
                / f"Iteration-{iteration}"
            )
            if not directory.exists():
                continue
            for path in sorted(directory.glob("snippet_id-*_output-it-*.json")):
                snippet_id, parsed_iteration = parse_snippet_and_iteration(path)
                with path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                normalized = data.get("normalized_score")
                groundtruth = data.get("groundtruth_score")
                score = data.get("score")
                invalid = data.get("likert_category") == "invalid"
                try:
                    normalized_float = float(normalized)
                    groundtruth_float = float(groundtruth)
                    raw_score_float = float(score)
                except Exception:
                    normalized_float = math.nan
                    groundtruth_float = math.nan
                    raw_score_float = math.nan
                    invalid = True
                rows.append({
                    "sample_key": f"{code_type}-{snippet_id}",
                    "snippet_id": snippet_id,
                    "iteration": parsed_iteration,
                    "dataset": "Scalabrino",
                    "language": "java",
                    "code_type": code_type,
                    "model": MODEL_DIR_NAME,
                    "prompt": "ZSL",
                    "top_p": top_p,
                    "temperature": temperature,
                    "score_20": raw_score_float,
                    "score": normalized_float,
                    "normalized_score": normalized_float,
                    "groundtruth_score": groundtruth_float,
                    "likert": data.get("likert_category") or (classify_likert(normalized_float) if not math.isnan(normalized_float) else "invalid"),
                    "source": "CODEVISIONARY_FSAS",
                    "invalid": invalid,
                    "path": str(path),
                })
    return rows


def corr_values(df: pd.DataFrame) -> tuple[float, float]:
    if len(df) < 2:
        return math.nan, math.nan
    pearson = df["score"].corr(df["groundtruth_score"], method="pearson")
    spearman = df["score"].corr(df["groundtruth_score"], method="spearman")
    return pearson, spearman


def compute_metrics(df: pd.DataFrame, expected_counts: dict[str, int]) -> pd.DataFrame:
    metrics = []
    subsets = [("java/code", df[df["code_type"] == "code"]), ("java/test", df[df["code_type"] == "test"]), ("java/all", df)]
    for subset_name, subset in subsets:
        valid = subset[~subset["invalid"]].dropna(subset=["score", "groundtruth_score"])
        sample_mean = (
            valid.groupby("sample_key", as_index=False)
            .agg(
                score=("score", "mean"),
                groundtruth_score=("groundtruth_score", "first"),
                code_type=("code_type", "first"),
                observed_iterations=("iteration", "nunique"),
            )
        )
        pearson, spearman = corr_values(sample_mean)
        mae = (sample_mean["score"] - sample_mean["groundtruth_score"]).abs().mean() if len(sample_mean) else math.nan

        stability_values = []
        for _sample_key, group in valid.groupby("sample_key"):
            if len(group) > 1:
                stability_values.append(float(group["score"].std(ddof=0)))
        stability = mean(stability_values) if stability_values else math.nan

        if subset_name == "java/code":
            expected = expected_counts["code"]
        elif subset_name == "java/test":
            expected = expected_counts["test"]
        else:
            expected = expected_counts["code"] + expected_counts["test"]
        invalid_rate = 1 - (len(valid) / expected) if expected else math.nan
        metrics.append({
            "subset": subset_name,
            "metric_level": "sample_mean",
            "expected_results": expected,
            "observed_results": len(subset),
            "valid_results": len(valid),
            "valid_samples": len(sample_mean),
            "invalid_results": expected - len(valid),
            "invalid_rate": invalid_rate,
            "pearson": pearson,
            "spearman": spearman,
            "mae": mae,
            "score_stability_std_mean": stability,
        })
        for iteration, iteration_df in valid.groupby("iteration"):
            pearson_i, spearman_i = corr_values(iteration_df)
            mae_i = (
                (iteration_df["score"] - iteration_df["groundtruth_score"]).abs().mean()
                if len(iteration_df)
                else math.nan
            )
            metrics.append({
                "subset": subset_name,
                "metric_level": f"iteration-{iteration}",
                "expected_results": expected // expected_counts.get("iterations", 1),
                "observed_results": len(iteration_df),
                "valid_results": len(iteration_df),
                "valid_samples": iteration_df["sample_key"].nunique(),
                "invalid_results": math.nan,
                "invalid_rate": math.nan,
                "pearson": pearson_i,
                "spearman": spearman_i,
                "mae": mae_i,
                "score_stability_std_mean": math.nan,
            })
    return pd.DataFrame(metrics)


def write_markdown(metrics: pd.DataFrame, path: Path) -> None:
    lines = ["# CodeVisionary CoReEval Scalabrino Metrics", ""]
    lines.append(metrics.to_markdown(index=False, floatfmt=".4f"))
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    output_root = Path(args.output_root)
    rows = load_rows(output_root, args.top_p, args.temperature, args.iterations)
    df = pd.DataFrame(rows)
    output_root.mkdir(parents=True, exist_ok=True)
    scores_path = output_root / "codevisionary_coreeval_scalabrino_scores.csv"
    metrics_path = output_root / "codevisionary_coreeval_scalabrino_metrics.csv"
    markdown_path = output_root / "codevisionary_coreeval_scalabrino_metrics.md"

    if df.empty:
        raise SystemExit(f"No CodeVisionary CoReEval output JSON files found under {output_root}")

    df.to_csv(scores_path, index=False)
    expected_counts = {"code": 124 * args.iterations, "test": 76 * args.iterations, "iterations": args.iterations}
    metrics = compute_metrics(df, expected_counts)
    metrics.to_csv(metrics_path, index=False)
    write_markdown(metrics, markdown_path)
    print(f"Saved scores: {scores_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved markdown: {markdown_path}")


if __name__ == "__main__":
    main()
