# SPDX-License-Identifier: MIT
"""Run CodeVisionary FSAS on CoReEval Scalabrino readability data."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from ..llm_client import OpenAICompatibleClient
from .prompts import rubric_for
from .score_report import ReadabilityScoreReporter


MODEL_DIR_NAME = "CODEVISIONARY_FSAS_GPT5.4MINI"
DEFAULT_MODEL = "openai/gpt-5.4-mini"
DEFAULT_OUTPUT_ROOT = Path("codevisionary_judge/coreeval_results")
DEFAULT_DATASET_ROOT = Path("CoReEval-072D/Datasets")


def parse_args():
    parser = argparse.ArgumentParser(description="Run CodeVisionary FSAS on CoReEval Scalabrino readability.")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT), help="CoReEval dataset directory.")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Output root directory.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenAI-compatible model name.")
    parser.add_argument("--api-key", default=None, help="API key. Defaults to OPENAI/OPENROUTER env vars.")
    parser.add_argument("--base-url", default=None, help="API base URL. Defaults to OPENAI/OPENROUTER env vars.")
    parser.add_argument("--api-key-script", default=None, help="Optional script containing OPENAI_APIKEY=\"...\".")
    parser.add_argument("--code-type", choices=["all", "code", "test"], default="all", help="Subset to run.")
    parser.add_argument("--iterations", type=int, default=5, help="Number of CoReEval-style iterations.")
    parser.add_argument("--current-iteration", type=int, default=None, help="Run only one iteration.")
    parser.add_argument("--sample-num", type=int, default=3, help="Number of CodeVisionary judges.")
    parser.add_argument("--temperature", type=float, default=0.5, help="Judge temperature.")
    parser.add_argument("--top-p", type=float, default=0.9, help="Recorded for CoReEval-compatible paths.")
    parser.add_argument("--max-round", type=int, default=4, help="Maximum negotiation rounds.")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max completion tokens per LLM call.")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N examples per selected code type.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing output JSON files.")
    return parser.parse_args()


def read_key_from_script(path: str | None) -> str | None:
    if not path:
        return None
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    match = re.search(r'OPENAI_APIKEY\s*=\s*"([^"]+)"', text)
    if match:
        return match.group(1)
    match = re.search(r"OPENAI_APIKEY\s*=\s*'([^']+)'", text)
    if match:
        return match.group(1)
    return None


def load_dataset(dataset_root: Path, code_type: str) -> list[dict[str, Any]]:
    suffix = "Code" if code_type == "code" else "Test"
    path = dataset_root / f"Scalabrino_java_{suffix}.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def classify_likert(score: float) -> str:
    if score < 2.5:
        return "unreadable"
    if score < 3.5:
        return "neutral"
    return "readable"


def normalize_score(score_20: float):
    if 0 <= score_20 <= 20:
        return round((score_20 / 20) * 4 + 1, 2)
    return "N/A"


def output_dir(output_root: Path, code_type: str, top_p: float, temperature: float, iteration: int) -> Path:
    return (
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


def save_response(
    path: Path,
    score: float,
    groundtruth_score: float,
    overall_report: str,
    judge_scores: list[Any],
    inter_scores_list: list[Any],
    inter_scores_per_list: list[Any],
    raw_outputs: dict[str, Any],
    initial_score: float,
    rubric: str,
) -> None:
    normalized = normalize_score(score)
    if normalized == "N/A":
        likert = "invalid"
    else:
        likert = classify_likert(float(normalized))
    result = {
        "score": score,
        "reasoning": overall_report,
        "groundtruth_score": groundtruth_score,
        "normalized_score": normalized,
        "likert_category": likert,
        "judge_scores": judge_scores,
        "inter_scores_list": inter_scores_list,
        "inter_scores_per_list": inter_scores_per_list,
        "overall_report": overall_report,
        "raw_outputs": raw_outputs,
        "initial_score": initial_score,
        "rubric": rubric,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def selected_iterations(args) -> range:
    env_iteration = os.getenv("CURRENT_ITERATION")
    if args.current_iteration is not None:
        return range(args.current_iteration, args.current_iteration + 1)
    if env_iteration:
        iteration = int(env_iteration)
        return range(iteration, iteration + 1)
    return range(1, args.iterations + 1)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    args = parse_args()
    dataset_root = Path(args.dataset_root)
    output_root = Path(args.output_root)
    api_key = args.api_key or read_key_from_script(args.api_key_script)
    base_url = args.base_url

    llm_client = OpenAICompatibleClient(
        model=args.model,
        api_key=api_key,
        base_url=base_url,
        max_tokens=args.max_tokens,
        top_p=args.top_p,
    )

    code_types = ["code", "test"] if args.code_type == "all" else [args.code_type]
    for iteration in selected_iterations(args):
        for code_type in code_types:
            rows = load_dataset(dataset_root, code_type)
            if args.limit is not None:
                rows = rows[: args.limit]
            rubric = rubric_for(code_type)
            print(f"[Scalabrino/java/{code_type}] Iteration {iteration}: {len(rows)} samples")
            for idx, row in enumerate(rows, start=1):
                snippet_id = row["snippet_id"]
                out_dir = output_dir(output_root, code_type, args.top_p, args.temperature, iteration)
                out_path = out_dir / f"snippet_id-{snippet_id}_output-it-{iteration}.json"
                if out_path.exists() and not args.overwrite:
                    print(f"Skipping existing output: {out_path}")
                    continue

                item = {
                    "id": snippet_id,
                    "code": row["code_snippet"],
                    "code_type": code_type,
                }
                reporter = ReadabilityScoreReporter(
                    model=args.model,
                    llm_client=llm_client,
                    sample_num=args.sample_num,
                    temperature=args.temperature,
                    max_turn=args.max_round,
                )
                try:
                    (
                        _trajectory,
                        final_score,
                        overall_report,
                        final_scores,
                        inter_scores_list,
                        inter_scores_per_list,
                        initial_score,
                    ) = reporter.run(item=item, rubric=rubric, trajectory=[])
                except Exception as exc:
                    save_response(
                        path=out_path,
                        score=-1,
                        groundtruth_score=row["mean_score"],
                        overall_report=f"ERROR: {exc}",
                        judge_scores=[],
                        inter_scores_list=[],
                        inter_scores_per_list=[],
                        raw_outputs={"error": str(exc)},
                        initial_score=-1,
                        rubric=rubric,
                    )
                    print(f"Saved invalid result for {idx}/{len(rows)} after error: {out_path}")
                    continue
                save_response(
                    path=out_path,
                    score=final_score,
                    groundtruth_score=row["mean_score"],
                    overall_report=overall_report,
                    judge_scores=[agent.scores for agent in reporter.agents],
                    inter_scores_list=inter_scores_list,
                    inter_scores_per_list=inter_scores_per_list,
                    raw_outputs=reporter.raw_outputs,
                    initial_score=initial_score,
                    rubric=rubric,
                )
                print(f"Saved {idx}/{len(rows)}: {out_path}")


if __name__ == "__main__":
    main()
