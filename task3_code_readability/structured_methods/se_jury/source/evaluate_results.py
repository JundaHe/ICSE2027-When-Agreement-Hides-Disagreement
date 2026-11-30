# SPDX-License-Identifier: MIT
"""Aggregate and evaluate SE-Jury CoReEval readability outputs."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd


DEFAULT_OUTPUT_ROOT = Path("se_jury_judge/coreeval_readability/results")
MODEL_DIR_NAME = "SE_JURY_GPT5.4MINI"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SE-Jury no-reference CoReEval Scalabrino outputs.")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--temperature", type=float, default=0.0)
    return parser.parse_args()


def parse_snippet(path: Path) -> tuple[int, int]:
    match = re.search(r"snippet_id-(\d+)_output-it-(\d+)\.json$", path.name)
    if not match:
        raise ValueError(f"Unexpected output filename: {path.name}")
    return int(match.group(1)), int(match.group(2))


def load_rows(output_root: Path, top_p: float, temperature: float) -> list[dict]:
    rows = []
    for code_type in ["code", "test"]:
        directory = (
            output_root
            / "Scalabrino"
            / "java"
            / code_type
            / MODEL_DIR_NAME
            / "ZSL"
            / str(top_p)
            / str(temperature)
        )
        if not directory.exists():
            continue
        for path in sorted(directory.glob("Iteration-*/snippet_id-*_output-it-*.json")):
            snippet_id, iteration = parse_snippet(path)
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            score = data.get("normalized_score")
            groundtruth = data.get("groundtruth_score")
            invalid = data.get("likert_category") == "invalid" or bool(data.get("fatal_parse_errors"))
            try:
                score_float = float(score)
                groundtruth_float = float(groundtruth)
            except Exception:
                score_float = math.nan
                groundtruth_float = math.nan
                invalid = True
            rows.append({
                "sample_key": f"{code_type}-{snippet_id}",
                "snippet_id": snippet_id,
                "iteration": int(data.get("iteration") or iteration),
                "dataset": "Scalabrino",
                "language": "java",
                "code_type": code_type,
                "model": MODEL_DIR_NAME,
                "prompt": "ZSL",
                "top_p": top_p,
                "temperature": temperature,
                "score": score_float,
                "normalized_score": score_float,
                "groundtruth_score": groundtruth_float,
                "likert": data.get("likert_category"),
                "source": "SE_JURY_NO_REFERENCE",
                "invalid": invalid,
                "strategy_scores": data.get("strategy_scores"),
                "strategy_scores_100": data.get("strategy_scores_100"),
                "path": str(path),
            })
    return rows


def corr_values(df: pd.DataFrame) -> tuple[float, float]:
    if len(df) < 2:
        return math.nan, math.nan
    pearson = df["score"].corr(df["groundtruth_score"], method="pearson")
    spearman = df["score"].corr(df["groundtruth_score"], method="spearman")
    return pearson, spearman


def aggregate_sample_mean(valid: pd.DataFrame) -> pd.DataFrame:
    if valid.empty:
        return valid.copy()
    return (
        valid.groupby(["sample_key", "snippet_id", "code_type"], as_index=False)
        .agg(
            score=("score", "mean"),
            normalized_score=("normalized_score", "mean"),
            groundtruth_score=("groundtruth_score", "first"),
            observed_iterations=("iteration", "nunique"),
            score_stability_std=("score", "std"),
        )
    )


def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    expected_counts = {"code": 124, "test": 76}
    metrics = []
    subsets = [("java/code", df[df["code_type"] == "code"]), ("java/test", df[df["code_type"] == "test"]), ("java/all", df)]
    for subset_name, subset in subsets:
        expected = expected_counts["code"] if subset_name == "java/code" else expected_counts["test"] if subset_name == "java/test" else 200
        valid = subset[~subset["invalid"]].dropna(subset=["score", "groundtruth_score"])
        sample_mean = aggregate_sample_mean(valid)
        pearson, spearman = corr_values(sample_mean)
        mae = (sample_mean["score"] - sample_mean["groundtruth_score"]).abs().mean() if len(sample_mean) else math.nan
        expected_results = expected * max(int(df["iteration"].nunique()), 1)
        metrics.append({
            "subset": subset_name,
            "metric_level": "sample_mean",
            "expected_results": expected_results,
            "observed_results": len(subset),
            "valid_results": len(valid),
            "valid_samples": sample_mean["sample_key"].nunique(),
            "invalid_results": expected_results - len(valid),
            "invalid_rate": 1 - (len(valid) / expected_results) if expected_results else math.nan,
            "pearson": pearson,
            "spearman": spearman,
            "mae": mae,
            "score_stability_std_mean": sample_mean["score_stability_std"].fillna(0.0).mean() if len(sample_mean) else math.nan,
        })
    return pd.DataFrame(metrics)


def write_markdown(metrics: pd.DataFrame, path: Path) -> None:
    lines = ["# SE-Jury CoReEval Scalabrino Full No-Reference Metrics", ""]
    columns = list(metrics.columns)
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for _, row in metrics.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append("nan" if math.isnan(value) else f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    rows = load_rows(output_root, args.top_p, args.temperature)
    if not rows:
        raise SystemExit(f"No SE-Jury CoReEval output JSON files found under {output_root}")
    df = pd.DataFrame(rows)
    output_root.mkdir(parents=True, exist_ok=True)
    scores_path = output_root / "se_jury_coreeval_scalabrino_full_no_reference_scores.csv"
    metrics_path = output_root / "se_jury_coreeval_scalabrino_full_no_reference_metrics.csv"
    markdown_path = output_root / "se_jury_coreeval_scalabrino_full_no_reference_metrics.md"
    df.to_csv(scores_path, index=False)
    metrics = compute_metrics(df)
    metrics.to_csv(metrics_path, index=False)
    write_markdown(metrics, markdown_path)
    print(f"Saved scores: {scores_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved markdown: {markdown_path}")


if __name__ == "__main__":
    main()
