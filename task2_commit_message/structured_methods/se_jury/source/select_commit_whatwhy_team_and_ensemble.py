# SPDX-License-Identifier: MIT
"""Select commit What/Why SE-Jury teams and export final scores."""

from __future__ import annotations

import argparse
from pathlib import Path

from core import (
    TEAM_SELECTION_SEED,
    TEAM_SELECTION_SIZE,
    build_whatwhy_final_rows,
    load_jsonl,
    metadata_by_base_id,
    select_dimension_team,
    write_final_outputs,
    write_selected_team,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Select What/Why teams and ensemble final scores.")
    parser.add_argument("--what-input", default="inputs/commit_message_developer_what_se_jury.jsonl")
    parser.add_argument("--why-input", default="inputs/commit_message_developer_why_se_jury.jsonl")
    parser.add_argument("--what-strategy-outputs", required=True)
    parser.add_argument("--why-strategy-outputs", required=True)
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--selection-size", type=int, default=TEAM_SELECTION_SIZE)
    parser.add_argument("--seed", type=int, default=TEAM_SELECTION_SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    what_outputs = load_jsonl(Path(args.what_strategy_outputs))
    why_outputs = load_jsonl(Path(args.why_strategy_outputs))
    what_team, what_df = select_dimension_team(what_outputs, args.selection_size, args.seed)
    why_team, why_df = select_dimension_team(why_outputs, args.selection_size, args.seed)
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
