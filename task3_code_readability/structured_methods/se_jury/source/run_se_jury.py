# SPDX-License-Identifier: MIT
"""Run SE-Jury no-reference strategies on CoReEval Scalabrino readability."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

PARENT = Path(__file__).resolve().parents[1]
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

import core as base_core  # noqa: E402
from prompts import ADAPTATION_NOTES, direct_assess_prompt, verify_prompt  # noqa: E402


DEFAULT_DATASET_ROOT = Path("CoReEval-072D/Datasets")
DEFAULT_OUTPUT_ROOT = Path("se_jury_judge/coreeval_readability/results")
DEFAULT_MODEL = "openai/gpt-5.4-mini"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
MODEL_DIR_NAME = "SE_JURY_GPT5.4MINI"
STRATEGIES = ["direct_assess_no_gt", "direct_assess_then_Validate"]
TEAM_NAMES = {"direct_assess_no_gt": "S1_1", "direct_assess_then_Validate": "S2"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SE-Jury no-reference on CoReEval Scalabrino readability.")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-key-script", default=None)
    parser.add_argument("--code-type", choices=["all", "code", "test"], default="all")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=base_core.DEFAULT_SEED)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_key_from_script(path: str | None) -> str | None:
    if not path:
        return None
    script_path = Path(path)
    if not script_path.exists():
        return None
    text = script_path.read_text(encoding="utf-8", errors="ignore")
    patterns = [
        r'OPENAI_APIKEY\s*=\s*"([^"]+)"',
        r"OPENAI_APIKEY\s*=\s*'([^']+)'",
        r'OPENAI_API_KEY\s*=\s*"([^"]+)"',
        r"OPENAI_API_KEY\s*=\s*'([^']+)'",
        r'OPENROUTER_API_KEY\s*=\s*"([^"]+)"',
        r"OPENROUTER_API_KEY\s*=\s*'([^']+)'",
        r'export\s+OPENAI_APIKEY\s*=\s*"([^"]+)"',
        r"export\s+OPENAI_APIKEY\s*=\s*'([^']+)'",
        r'export\s+OPENAI_API_KEY\s*=\s*"([^"]+)"',
        r"export\s+OPENAI_API_KEY\s*=\s*'([^']+)'",
        r'export\s+OPENROUTER_API_KEY\s*=\s*"([^"]+)"',
        r"export\s+OPENROUTER_API_KEY\s*=\s*'([^']+)'",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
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


def make_task_descriptions(code: str, code_type: str, strategy: str) -> dict[str, Any]:
    if strategy == "direct_assess_no_gt":
        return {
            "write_direct_assess": base_core.adapted_task_config(
                strategy,
                "summarization",
                "write_direct_assess",
                direct_assess_prompt(code, code_type),
            )
        }
    if strategy == "direct_assess_then_Validate":
        return {
            "write_direct_assess": base_core.adapted_task_config(
                strategy,
                "summarization",
                "write_direct_assess",
                direct_assess_prompt(code, code_type),
            ),
            "verify_direct_assess": base_core.adapted_task_config(
                strategy,
                "summarization",
                "verify_direct_assess",
                verify_prompt(code, code_type),
            ),
        }
    raise ValueError(f"Unsupported strategy: {strategy}")


def run_strategy(
    row: dict[str, Any],
    code_type: str,
    strategy: str,
    client: base_core.OpenAICompatibleClient,
    temperature: float,
    seed: int | None,
) -> dict[str, Any]:
    code = row["code_snippet"]
    task_descriptions = make_task_descriptions(code, code_type, strategy)
    agent_config = base_core.load_agent_config(strategy, "summarization")
    raw_output, intermediate_outputs = base_core.run_source_aligned_strategy(
        strategy,
        task_descriptions,
        agent_config,
        client,
        temperature=temperature,
        seed=seed,
    )
    score_100, parse_error = base_core.extract_score(raw_output)
    mapped = base_core.map_score(score_100, 1.0, 5.0)
    return {
        "strategy": strategy,
        "team_name": TEAM_NAMES[strategy],
        "score_100": score_100,
        "mapped_score": mapped,
        "raw_output": raw_output,
        "intermediate_outputs": intermediate_outputs,
        "parse_error": parse_error,
    }


def output_dir(output_root: Path, code_type: str, top_p: float, temperature: float) -> Path:
    return output_root / "Scalabrino" / "java" / code_type / MODEL_DIR_NAME / "ZSL" / str(top_p) / str(temperature)


def sample_output_path(out_dir: Path, snippet_id: int, iteration: int) -> Path:
    return out_dir / f"Iteration-{iteration}" / f"snippet_id-{snippet_id}_output-it-{iteration}.json"


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=base_core.json_default)


def build_result(row: dict[str, Any], code_type: str, strategy_results: list[dict[str, Any]], iteration: int) -> dict[str, Any]:
    fatal_parse_errors = {
        item["team_name"]: item["parse_error"]
        for item in strategy_results
        if item.get("parse_error") == "parse_failed_default_zero"
    }
    valid_scores = [float(item["mapped_score"]) for item in strategy_results if item.get("team_name") not in fatal_parse_errors]
    if fatal_parse_errors or len(valid_scores) != len(strategy_results):
        final_score = math.nan
        likert = "invalid"
    else:
        final_score = sum(valid_scores) / len(valid_scores)
        likert = classify_likert(final_score)
    strategy_scores = {item["team_name"]: item["mapped_score"] for item in strategy_results}
    raw_outputs = {item["team_name"]: item["raw_output"] for item in strategy_results}
    reasoning_parts = []
    for item in strategy_results:
        reason = str(item["raw_output"]).split("[END]", 1)[-1].strip()
        if reason:
            reasoning_parts.append(f"{item['team_name']}: {reason}")
    return {
        "snippet_id": int(row["snippet_id"]),
        "iteration": iteration,
        "dataset": "Scalabrino",
        "language": "java",
        "code_type": code_type,
        "strategy_scores": strategy_scores,
        "strategy_scores_100": {item["team_name"]: item["score_100"] for item in strategy_results},
        "selected_team": "S1_1+S2",
        "score": None if math.isnan(final_score) else round(final_score, 6),
        "normalized_score": None if math.isnan(final_score) else round(final_score, 6),
        "groundtruth_score": float(row["mean_score"]),
        "likert_category": likert,
        "reasoning": "\n".join(reasoning_parts),
        "raw_outputs": raw_outputs,
        "intermediate_outputs": {item["team_name"]: item["intermediate_outputs"] for item in strategy_results},
        "parse_errors": {item["team_name"]: item["parse_error"] for item in strategy_results if item.get("parse_error")},
        "fatal_parse_errors": fatal_parse_errors,
        "adaptation_notes": ADAPTATION_NOTES,
    }


def run_subset(
    rows: list[dict[str, Any]],
    code_type: str,
    args: argparse.Namespace,
    client: base_core.OpenAICompatibleClient,
) -> list[dict[str, Any]]:
    active_rows = rows[: args.limit] if args.limit is not None else rows
    out_dir = output_dir(Path(args.output_root), code_type, args.top_p, args.temperature)
    outputs: list[dict[str, Any]] = []
    for index, row in enumerate(active_rows, 1):
        snippet_id = int(row["snippet_id"])
        for iteration in range(1, args.iterations + 1):
            out_path = sample_output_path(out_dir, snippet_id, iteration)
            if out_path.exists() and not args.overwrite:
                with out_path.open("r", encoding="utf-8") as f:
                    outputs.append(json.load(f))
                print(f"[{code_type} {index}/{len(active_rows)} it={iteration}/{args.iterations}] snippet_id={snippet_id} exists; skip")
                continue
            strategy_results = []
            iteration_seed = None if args.seed is None else args.seed + iteration - 1
            for strategy in STRATEGIES:
                print(f"[{code_type} {index}/{len(active_rows)} it={iteration}/{args.iterations}] snippet_id={snippet_id} strategy={strategy}")
                strategy_results.append(run_strategy(row, code_type, strategy, client, args.temperature, iteration_seed))
            result = build_result(row, code_type, strategy_results, iteration)
            write_json(out_path, result)
            outputs.append(result)
    return outputs


def main() -> None:
    args = parse_args()
    api_key = args.api_key or read_key_from_script(args.api_key_script) or os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    client = base_core.OpenAICompatibleClient(
        model=args.model,
        api_key=api_key,
        base_url=args.base_url,
        max_tokens=args.max_tokens,
    )
    client.top_p = args.top_p
    all_outputs: list[dict[str, Any]] = []
    selected_code_types = ["code", "test"] if args.code_type == "all" else [args.code_type]
    for code_type in selected_code_types:
        rows = load_dataset(Path(args.dataset_root), code_type)
        subset_outputs = run_subset(rows, code_type, args, client)
        all_outputs.extend(subset_outputs)
        print(f"{code_type}: {len(subset_outputs)} outputs")
    print(f"all: {len(all_outputs)} outputs")


if __name__ == "__main__":
    main()
