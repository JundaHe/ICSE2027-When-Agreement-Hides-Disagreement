# SPDX-License-Identifier: MIT
"""Code-summary adaptation for the extracted SE-Jury method.

This module keeps SE-Jury's score extraction, 20-sample team selection, and
ensemble averaging. The task adaptation is deliberately conservative:
code-summary data has no gold/reference summary, so only no-GT strategies
S1_1 and S2 are available here.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PARENT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("se_jury_base_core", PARENT / "core.py")
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("Cannot load parent SE-Jury core.py")
_BASE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _BASE
_SPEC.loader.exec_module(_BASE)

DEFAULT_MODEL = "openai/gpt-5.4-mini"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 2048
DEFAULT_SEED = _BASE.DEFAULT_SEED
TEAM_SELECTION_SEED = _BASE.TEAM_SELECTION_SEED
TEAM_SELECTION_SIZE = _BASE.TEAM_SELECTION_SIZE

adapted_task_config = _BASE.adapted_task_config
OpenAICompatibleClient = _BASE.OpenAICompatibleClient
StrategyResult = _BASE.StrategyResult
STRATEGY_TEAM_NAMES = _BASE.STRATEGY_TEAM_NAMES
ensemble_with_team = _BASE.ensemble_with_team
evaluation_score = _BASE.evaluation_score
extract_score = _BASE.extract_score
json_default = _BASE.json_default
load_agent_config = _BASE.load_agent_config
map_score = _BASE.map_score
pivot_strategy_outputs = _BASE.pivot_strategy_outputs
render_template = _BASE.render_template
result_to_dict = _BASE.result_to_dict
run_source_aligned_strategy = _BASE.run_source_aligned_strategy
select_team = _BASE.select_team
write_jsonl = _BASE.write_jsonl

PROMPT_PATH = Path(__file__).resolve().parent / "configs" / "prompts.yaml"
CODE_SUMMARY_STRATEGIES = ["direct_assess_no_gt", "direct_assess_then_Validate"]
TEAM_COLUMNS = ["S1_1", "S2"]
DIMENSIONS = ["content", "conciseness", "fluency"]
DIMENSION_LABEL_COLS = {
    "content": "CA_median",
    "conciseness": "Conciseness_median",
    "fluency": "Fluency_median",
}
DIMENSION_FINAL_COLS = {
    "content": "final_content_adequacy",
    "conciseness": "final_conciseness",
    "fluency": "final_fluency",
}
DIMENSION_PREFIXES = {
    "content": "content",
    "conciseness": "conciseness",
    "fluency": "fluency",
}
ADAPTATION_NOTES = [
    "SE-Jury strategy structure is preserved, but code-summary scoring is adapted to the original three criteria.",
    "The original code-summary data has no gold/reference summary, so S3/S4/S5 are disabled for this adaptation.",
    "Strategy execution uses the original CrewAI Agent/Task/Crew sequential flow with context=[previous_task] for multi-step strategies.",
    "Each run outputs one 0-100 score with the original [END] parsing convention, then maps the score back to the 1-5 code-summary scale.",
]


def load_prompts() -> dict[str, Any]:
    with PROMPT_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def task_description(prompts: dict[str, Any], dimension: str, strategy: str, task_name: str) -> str:
    return str(prompts[dimension][strategy][task_name])


def task_descriptions_for_strategy(
    prompts: dict[str, Any],
    dimension: str,
    strategy: str,
    variables: dict[str, Any],
) -> dict[str, str]:
    if strategy == "direct_assess_no_gt":
        description = render_template(
            task_description(prompts, dimension, strategy, "write_direct_assess"),
            variables,
        )
        return {
            "write_direct_assess": adapted_task_config(strategy, "summarization", "write_direct_assess", description)
        }
    if strategy == "direct_assess_then_Validate":
        description1 = render_template(
            task_description(prompts, dimension, strategy, "write_direct_assess"),
            variables,
        )
        description2 = render_template(
            task_description(prompts, dimension, strategy, "verify_direct_assess"),
            variables,
        )
        return {
            "write_direct_assess": adapted_task_config(strategy, "summarization", "write_direct_assess", description1),
            "verify_direct_assess": adapted_task_config(strategy, "summarization", "verify_direct_assess", description2),
        }
    raise ValueError(f"Unknown code-summary strategy: {strategy}")


def variables_for_row(row: dict[str, Any]) -> dict[str, Any]:
    return {"CODE": row.get("input", ""), "TEXT": row.get("prediction", "")}


def read_code_summary_csv(path: Path, language: str) -> list[dict[str, Any]]:
    df = pd.read_csv(path)
    required = ["target", "summary_postprocessed", "target_id", "generated_by", *DIMENSION_LABEL_COLS.values()]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    rows: list[dict[str, Any]] = []
    lang_key = language.lower()
    for source_row, row in df.reset_index(drop=True).iterrows():
        comment = row["summary_postprocessed"]
        if pd.isna(comment):
            raise ValueError(f"Missing summary_postprocessed at {language} row {source_row}")
        rows.append({
            "id": f"code_summarization_{lang_key}_{source_row}",
            "task_type": "summarization",
            "language": language,
            "source_row": int(source_row),
            "target_id": str(row["target_id"]),
            "generated_by": row["generated_by"],
            "input": row["target"],
            "prediction": comment,
            "labels": {
                "content": float(row["CA_median"]),
                "conciseness": float(row["Conciseness_median"]),
                "fluency": float(row["Fluency_median"]),
            },
        })
    return rows


def run_strategy_on_row(
    row: dict[str, Any],
    dimension: str,
    strategy: str,
    client: OpenAICompatibleClient,
    target_min: float = 1.0,
    target_max: float = 5.0,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int | None = DEFAULT_SEED,
) -> StrategyResult:
    if dimension not in DIMENSIONS:
        raise ValueError(f"Unsupported dimension: {dimension}")
    if strategy not in CODE_SUMMARY_STRATEGIES:
        raise ValueError(f"Code-summary adaptation only supports {CODE_SUMMARY_STRATEGIES}, got {strategy}")
    prompts = load_prompts()
    variables = variables_for_row(row)
    task_descriptions = task_descriptions_for_strategy(prompts, dimension, strategy, variables)
    agent_config = load_agent_config(strategy, "summarization")
    raw_output, intermediate_outputs = run_source_aligned_strategy(
        strategy,
        task_descriptions,
        agent_config,
        client,
        temperature=temperature,
        seed=seed,
    )

    score, parse_error = extract_score(raw_output)
    mapped = map_score(score, target_min, target_max)
    label = row["labels"][dimension]
    return StrategyResult(
        id=str(row["id"]),
        task_type="summarization",
        strategy=strategy,
        team_name=STRATEGY_TEAM_NAMES[strategy],
        score=score,
        mapped_score=mapped,
        evaluation_score=evaluation_score(mapped, target_min, target_max),
        raw_output=raw_output,
        intermediate_outputs=intermediate_outputs,
        label=float(label),
        parse_error=parse_error,
    )


def result_to_code_summary_dict(result: StrategyResult, dimension: str, source_row: dict[str, Any]) -> dict[str, Any]:
    out = result_to_dict(result)
    out["dimension"] = dimension
    out["language"] = source_row["language"]
    out["target_id"] = source_row["target_id"]
    out["source_row"] = source_row["source_row"]
    out["generated_by"] = source_row["generated_by"]
    out["adaptation_notes"] = ADAPTATION_NOTES
    return out


def run_dimension_strategies(
    rows: list[dict[str, Any]],
    output_path: Path,
    dimension: str,
    client: OpenAICompatibleClient,
    strategies: list[str] | None = None,
    target_min: float = 1.0,
    target_max: float = 5.0,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int | None = DEFAULT_SEED,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    strategies = strategies or CODE_SUMMARY_STRATEGIES
    active_rows = rows[:limit] if limit is not None else rows
    outputs: list[dict[str, Any]] = []
    for index, row in enumerate(active_rows, 1):
        for strategy in strategies:
            print(f"[{row['language']} {dimension} {index}/{len(active_rows)}] id={row['id']} strategy={strategy}")
            result = run_strategy_on_row(
                row,
                dimension,
                strategy,
                client,
                target_min=target_min,
                target_max=target_max,
                temperature=temperature,
                seed=seed,
            )
            outputs.append(result_to_code_summary_dict(result, dimension, row))
    write_jsonl(output_path, outputs)
    return outputs


def selection_ids_for_rows(rows: list[dict[str, Any]], selection_size: int, seed: int) -> list[str]:
    if len(rows) < selection_size:
        raise ValueError(f"Need at least {selection_size} rows, found {len(rows)}")
    rng = random.Random(seed)
    indices = sorted(rng.sample(list(range(len(rows))), selection_size))
    return [str(rows[index]["id"]) for index in indices]


def select_dimension_team_with_fixed_ids(
    strategy_outputs: list[dict[str, Any]],
    selection_ids: list[str],
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    selection_size = len(selection_ids)
    outputs = []
    selection_set = set(selection_ids)
    for row in strategy_outputs:
        copied = dict(row)
        if copied["id"] not in selection_set:
            copied["label"] = None
        outputs.append(copied)
    selected_team, _, _ = select_team(
        outputs,
        selection_size=selection_size,
        seed=seed,
        round_team_average_for_selection=True,
    )
    if set(selected_team["selection_ids"]) != set(selection_ids):
        # The base selector samples from labeled rows. Since only fixed ids keep
        # labels, this should be deterministic and complete; fail loudly if not.
        raise RuntimeError(
            "Fixed selection ids were not preserved by base SE-Jury selection: "
            f"expected {selection_ids}, got {selected_team['selection_ids']}"
        )
    full_df = pivot_strategy_outputs(outputs)
    final_df = ensemble_with_team(full_df, selected_team)
    return selected_team, final_df


def used_scores(row: pd.Series, team: list[str]) -> dict[str, Any]:
    return {name: row.get(name) for name in team if pd.notna(row.get(name))}


def metadata_by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        row["id"]: {
            "id": row["id"],
            "language": row["language"],
            "target_id": row["target_id"],
            "generated_by": row["generated_by"],
            "source_row": row["source_row"],
            "human_content_adequacy": row["labels"]["content"],
            "human_conciseness": row["labels"]["conciseness"],
            "human_fluency": row["labels"]["fluency"],
            "adaptation_notes": ADAPTATION_NOTES,
        }
        for row in rows
    }


def build_final_rows(
    rows: list[dict[str, Any]],
    final_dfs: dict[str, pd.DataFrame],
    selected_teams: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    metadata = metadata_by_id(rows)
    lookups = {
        dimension: {row["id"]: row for _, row in df.iterrows()}
        for dimension, df in final_dfs.items()
    }
    common_ids = sorted(set.intersection(*(set(lookup) for lookup in lookups.values())))
    output_rows: list[dict[str, Any]] = []
    for row_id in common_ids:
        out = dict(metadata[row_id])
        for dimension in DIMENSIONS:
            prefix = DIMENSION_PREFIXES[dimension]
            final_row = lookups[dimension][row_id]
            team = selected_teams[dimension]["combination_names"]
            out[f"{prefix}_selected_team"] = "+".join(team)
            for col in TEAM_COLUMNS:
                out[f"{prefix}_{col}_score"] = None if pd.isna(final_row.get(col)) else final_row.get(col)
            out[f"{prefix}_used_scores"] = used_scores(final_row, team)
            out[DIMENSION_FINAL_COLS[dimension]] = (
                None if pd.isna(final_row.get("se_jury_score")) else final_row.get("se_jury_score")
            )
        output_rows.append(out)
    return output_rows


def write_selected_team(path: Path, selected_team: dict[str, Any], disabled_strategies: list[str] | None = None) -> None:
    data = dict(selected_team)
    data["disabled_strategies"] = disabled_strategies or ["S3", "S4", "S5"]
    data["adaptation_notes"] = ADAPTATION_NOTES
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")
    print(f"wrote {path}")


def write_final_outputs(jsonl_path: Path, csv_path: Path, rows: list[dict[str, Any]]) -> None:
    write_jsonl(jsonl_path, rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_rows = []
    for row in rows:
        csv_row = {}
        for key, value in row.items():
            if isinstance(value, (dict, list)):
                csv_row[key] = json.dumps(value, ensure_ascii=False, default=json_default)
            else:
                csv_row[key] = value
        csv_rows.append(csv_row)
    fieldnames = list(csv_rows[0].keys()) if csv_rows else []
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"wrote {csv_path}")
