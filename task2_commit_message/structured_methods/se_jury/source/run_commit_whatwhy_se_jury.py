# SPDX-License-Identifier: MIT
"""One-shot runner for commit What/Why SE-Jury adaptation."""

from __future__ import annotations

import argparse
from pathlib import Path

from core import (
    COMMIT_STRATEGIES,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    OpenAICompatibleClient,
    TEAM_SELECTION_SEED,
    TEAM_SELECTION_SIZE,
    build_whatwhy_final_rows,
    load_jsonl,
    metadata_by_base_id,
    run_dimension_strategies,
    select_dimension_team,
    write_final_outputs,
    write_selected_team,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run commit What/Why SE-Jury end to end.")
    parser.add_argument("--what-input", default="inputs/commit_message_developer_what_se_jury.jsonl")
    parser.add_argument("--why-input", default="inputs/commit_message_developer_why_se_jury.jsonl")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--strategies", default="", help="Comma-separated strategies. Empty runs all commit strategies.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--selection-seed", type=int, default=TEAM_SELECTION_SEED)
    parser.add_argument("--selection-size", type=int, default=TEAM_SELECTION_SIZE)
    parser.add_argument("--target-min", type=float, default=0.0)
    parser.add_argument("--target-max", type=float, default=4.0)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()] or COMMIT_STRATEGIES
    client = OpenAICompatibleClient(model=args.model, max_tokens=args.max_tokens)

    what_outputs = run_dimension_strategies(
        Path(args.what_input),
        out_dir / "strategy_outputs_what.jsonl",
        "what",
        client,
        strategies=strategies,
        target_min=args.target_min,
        target_max=args.target_max,
        temperature=args.temperature,
        seed=args.seed,
        limit=args.limit,
    )
    why_outputs = run_dimension_strategies(
        Path(args.why_input),
        out_dir / "strategy_outputs_why.jsonl",
        "why",
        client,
        strategies=strategies,
        target_min=args.target_min,
        target_max=args.target_max,
        temperature=args.temperature,
        seed=args.seed,
        limit=args.limit,
    )

    what_team, what_df = select_dimension_team(what_outputs, args.selection_size, args.selection_seed)
    why_team, why_df = select_dimension_team(why_outputs, args.selection_size, args.selection_seed)
    metadata = metadata_by_base_id(Path(args.what_input))
    rows = build_whatwhy_final_rows(what_df, why_df, what_team, why_team, metadata)

    write_selected_team(out_dir / "selected_team_what.json", what_team)
    write_selected_team(out_dir / "selected_team_why.json", why_team)
    write_final_outputs(
        out_dir / "se_jury_commit_whatwhy_results.jsonl",
        out_dir / "se_jury_commit_whatwhy_final_scores.csv",
        rows,
    )
    print(f"what team: {what_team['combination_names']}")
    print(f"why team: {why_team['combination_names']}")
    print(f"final rows: {len(rows)}")


if __name__ == "__main__":
    main()
