# SPDX-License-Identifier: MIT
"""Run the context-wrapped SE-Jury code-summary human-reference adaptation."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .humanref_wrapped_core import (
        DEFAULT_MAX_TOKENS,
        DEFAULT_MODEL,
        DEFAULT_SEED,
        DEFAULT_TEMPERATURE,
        DIMENSIONS,
        GROUPS,
        OpenAICompatibleClient,
        TEAM_SELECTION_SEED,
        TEAM_SELECTION_SIZE,
        build_final_rows,
        fail_on_scale_drift,
        group_for_row,
        read_code_summary_csv_humanref,
        run_dimension_strategies,
        select_dimension_team_with_fixed_ids,
        selection_ids_for_rows,
        strategies_for_group,
        summarize_strategy_scale,
        write_final_outputs,
        write_selected_team,
    )
except ImportError:
    from humanref_wrapped_core import (
        DEFAULT_MAX_TOKENS,
        DEFAULT_MODEL,
        DEFAULT_SEED,
        DEFAULT_TEMPERATURE,
        DIMENSIONS,
        GROUPS,
        OpenAICompatibleClient,
        TEAM_SELECTION_SEED,
        TEAM_SELECTION_SIZE,
        build_final_rows,
        fail_on_scale_drift,
        group_for_row,
        read_code_summary_csv_humanref,
        run_dimension_strategies,
        select_dimension_team_with_fixed_ids,
        selection_ids_for_rows,
        strategies_for_group,
        summarize_strategy_scale,
        write_final_outputs,
        write_selected_team,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Run context-wrapped code-summary SE-Jury human-reference adaptation.")
    parser.add_argument("--java-input", default="data/CS-benchmark-Java.csv")
    parser.add_argument("--python-input", default="data/CS-benchmark-Python.csv")
    parser.add_argument("--out-dir", default="se_jury_humanref_wrapped/code_summary/results_humanref_contextual_wrapped")
    parser.add_argument("--languages", default="Java,Python", help="Comma-separated languages: Java,Python")
    parser.add_argument("--groups", default="model_generated,human_written", help="Comma-separated groups.")
    parser.add_argument("--dimensions", default=",".join(DIMENSIONS), help="Comma-separated dimensions: content,conciseness,fluency")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--selection-seed", type=int, default=TEAM_SELECTION_SEED)
    parser.add_argument("--selection-size", type=int, default=TEAM_SELECTION_SIZE)
    parser.add_argument("--target-min", type=float, default=1.0)
    parser.add_argument("--target-max", type=float, default=5.0)
    parser.add_argument("--limit", type=int, default=None, help="Limit rows per language after reference joining.")
    parser.add_argument("--strategies-only", action="store_true", help="Only run strategy outputs; skip team selection and ensemble.")
    parser.add_argument(
        "--selection-only",
        action="store_true",
        help="Run only the SE-Jury row-level selection samples. Requires --strategies-only.",
    )
    parser.add_argument("--skip-scale-audit", action="store_true", help="Do not stop on 1-10-like scale drift.")
    return parser.parse_args()


def input_for_language(args, language: str) -> Path:
    if language == "Java":
        return Path(args.java_input)
    if language == "Python":
        return Path(args.python_input)
    raise ValueError(f"Unsupported language: {language}")


def safe_name(value: str) -> str:
    return value.lower().replace("-", "_")


def write_scale_audit(out_dir: Path, language: str, group: str, dimension: str, strategy_outputs: list[dict]) -> None:
    audit = summarize_strategy_scale(strategy_outputs)
    path = out_dir / f"scale_audit_{language.lower()}_{safe_name(group)}_{dimension}.csv"
    audit.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"wrote {path}")


def main():
    args = parse_args()
    if args.selection_only and not args.strategies_only:
        raise ValueError("--selection-only must be used with --strategies-only.")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    requested_groups = [part.strip() for part in args.groups.split(",") if part.strip()]
    bad_groups = [group for group in requested_groups if group not in GROUPS]
    if bad_groups:
        raise ValueError(f"Unsupported groups: {bad_groups}; supported={GROUPS}")
    requested_dimensions = [part.strip() for part in args.dimensions.split(",") if part.strip()]
    bad_dimensions = [dimension for dimension in requested_dimensions if dimension not in DIMENSIONS]
    if bad_dimensions:
        raise ValueError(f"Unsupported dimensions: {bad_dimensions}; supported={DIMENSIONS}")
    if not args.strategies_only and set(requested_dimensions) != set(DIMENSIONS):
        raise ValueError("--dimensions can only select a subset when --strategies-only is used.")

    client = OpenAICompatibleClient(model=args.model, max_tokens=args.max_tokens)
    all_final_rows = []
    for language in [part.strip() for part in args.languages.split(",") if part.strip()]:
        rows = read_code_summary_csv_humanref(input_for_language(args, language), language)
        if args.limit is not None:
            rows = rows[:args.limit]
        language_final_rows = []

        for group in requested_groups:
            group_rows = [row for row in rows if group_for_row(row) == group]
            if not group_rows:
                print(f"{language} {group}: no rows, skipping.")
                continue
            strategies = strategies_for_group(group)
            fixed_selection_ids = []
            if args.selection_only or not args.strategies_only:
                fixed_selection_ids = selection_ids_for_rows(group_rows, args.selection_size, args.selection_seed)
            if args.selection_only:
                selected_id_set = set(fixed_selection_ids)
                group_rows = [row for row in group_rows if row["id"] in selected_id_set]
                print(
                    f"{language} {group}: selection-only rows={len(group_rows)} "
                    f"seed={args.selection_seed} selection_size={args.selection_size}"
                )

            final_dfs = {}
            selected_teams = {}
            for dimension in requested_dimensions:
                group_name = safe_name(group)
                strategy_outputs = run_dimension_strategies(
                    group_rows,
                    out_dir / f"strategy_outputs_{language.lower()}_{group_name}_{dimension}.jsonl",
                    dimension,
                    client,
                    strategies=strategies,
                    target_min=args.target_min,
                    target_max=args.target_max,
                    temperature=args.temperature,
                    seed=args.seed,
                )
                write_scale_audit(out_dir, language, group, dimension, strategy_outputs)
                if not args.skip_scale_audit:
                    fail_on_scale_drift(strategy_outputs, f"{language} {group} {dimension}")
                if args.strategies_only:
                    continue
                selected_team, final_df = select_dimension_team_with_fixed_ids(
                    strategy_outputs,
                    fixed_selection_ids,
                    args.selection_seed,
                )
                selected_teams[dimension] = selected_team
                final_dfs[dimension] = final_df
                write_selected_team(
                    out_dir / f"selected_team_{language.lower()}_{group_name}_{dimension}.json",
                    selected_team,
                    language,
                    dimension,
                    group,
                )

            if args.strategies_only:
                print(f"{language} {group}: strategies-only mode completed; skipped team selection and ensemble.")
                continue

            group_final_rows = build_final_rows(group_rows, final_dfs, selected_teams)
            write_final_outputs(
                out_dir / f"se_jury_code_summary_humanref_wrapped_{language.lower()}_{safe_name(group)}_results.jsonl",
                out_dir / f"se_jury_code_summary_humanref_wrapped_{language.lower()}_{safe_name(group)}_final_scores.csv",
                group_final_rows,
            )
            language_final_rows.extend(group_final_rows)
            print(f"{language} {group} wrapped final rows: {len(group_final_rows)}")

        if args.strategies_only:
            continue

        write_final_outputs(
            out_dir / f"se_jury_code_summary_humanref_wrapped_{language.lower()}_results.jsonl",
            out_dir / f"se_jury_code_summary_humanref_wrapped_{language.lower()}_final_scores.csv",
            language_final_rows,
        )
        all_final_rows.extend(language_final_rows)
        print(f"{language} wrapped humanref final rows: {len(language_final_rows)}")

    if not args.strategies_only:
        write_final_outputs(
            out_dir / "se_jury_code_summary_humanref_wrapped_results.jsonl",
            out_dir / "se_jury_code_summary_humanref_wrapped_final_scores.csv",
            all_final_rows,
        )
        print(f"all wrapped humanref final rows: {len(all_final_rows)}")


if __name__ == "__main__":
    main()
