# SPDX-License-Identifier: MIT
"""Human-reference code-summary adaptation for the extracted SE-Jury method."""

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

HERE = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location("code_summary_base_core", HERE / "core.py")
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("Cannot load code_summary/core.py")
_BASE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _BASE
_SPEC.loader.exec_module(_BASE)

DEFAULT_MODEL = _BASE.DEFAULT_MODEL
DEFAULT_TEMPERATURE = _BASE.DEFAULT_TEMPERATURE
DEFAULT_MAX_TOKENS = _BASE.DEFAULT_MAX_TOKENS
DEFAULT_SEED = _BASE.DEFAULT_SEED
TEAM_SELECTION_SEED = _BASE.TEAM_SELECTION_SEED
TEAM_SELECTION_SIZE = _BASE.TEAM_SELECTION_SIZE

adapted_task_config = _BASE.adapted_task_config
OpenAICompatibleClient = _BASE.OpenAICompatibleClient
StrategyResult = _BASE.StrategyResult
STRATEGY_TEAM_NAMES = _BASE.STRATEGY_TEAM_NAMES
DIMENSIONS = _BASE.DIMENSIONS
DIMENSION_LABEL_COLS = _BASE.DIMENSION_LABEL_COLS
DIMENSION_FINAL_COLS = _BASE.DIMENSION_FINAL_COLS
DIMENSION_PREFIXES = _BASE.DIMENSION_PREFIXES
ensemble_with_team = _BASE.ensemble_with_team
evaluation_score = _BASE.evaluation_score
extract_score = _BASE.extract_score
json_default = _BASE.json_default
load_agent_config = _BASE.load_agent_config
map_score = _BASE.map_score
render_template = _BASE.render_template
result_to_dict = _BASE.result_to_dict
run_source_aligned_strategy = _BASE.run_source_aligned_strategy
select_dimension_team_with_fixed_ids = _BASE.select_dimension_team_with_fixed_ids
selection_ids_for_rows = _BASE.selection_ids_for_rows
used_scores = _BASE.used_scores
write_jsonl = _BASE.write_jsonl

PROMPT_PATH = HERE / "configs" / "prompts_humanref.yaml"
HUMAN_WRITTEN = "human_written"
HUMAN_STRATEGIES = ["direct_assess_no_gt", "direct_assess_then_Validate"]
MODEL_STRATEGIES = [
    "direct_assess_no_gt",
    "direct_assess",
    "direct_assess_then_Validate",
    "direct_compare",
    "analyze_gt_then_validate",
]
TEAM_COLUMNS = ["S1_1", "S1_2", "S2", "S3", "S4"]
GROUPS = ["model_generated", "human_written"]

ADAPTATION_NOTES = [
    "This is a separate human-reference code-summary adaptation; old no-reference results are not overwritten.",
    "For model-generated summaries, human_written.summary_postprocessed is used as GT/reference, matching SE-Jury summarization's originalComment role.",
    "For human_written summaries, no reference is provided; only S1_1 and S2 are used.",
    "S5 is not used because the original SE-Jury summarization analysis does not include test_gene_reason.",
    "Strategy execution uses the original CrewAI Agent/Task/Crew sequential flow with context=[previous_task] for multi-step strategies.",
    "Each strategy outputs one 0-100 score with the original [END] parsing convention, then maps back to the 1-5 code-summary scale.",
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
    group: str,
) -> dict[str, str]:
    if strategy in {"direct_assess", "direct_assess_no_gt"}:
        description = render_template(
            task_description(prompts, dimension, strategy, "write_direct_assess"),
            variables,
        )
        return {
            "write_direct_assess": adapted_task_config(strategy, "summarization", "write_direct_assess", description)
        }
    if strategy == "direct_compare":
        description = render_template(
            task_description(prompts, dimension, strategy, "write_compare_assess"),
            variables,
        )
        return {
            "write_compare_assess": adapted_task_config(strategy, "summarization", "write_compare_assess", description)
        }
    if strategy == "direct_assess_then_Validate":
        first_task = "write_direct_assess_no_gt" if group == "human_written" else "write_direct_assess"
        verify_task = "verify_direct_assess_no_gt" if group == "human_written" else "verify_direct_assess"
        description1 = render_template(
            task_description(prompts, dimension, strategy, first_task),
            variables,
        )
        description2 = render_template(
            task_description(prompts, dimension, strategy, verify_task),
            variables,
        )
        return {
            "write_direct_assess": adapted_task_config(
                strategy,
                "summarization",
                "write_direct_assess",
                description1,
                source_task_name="write_direct_assess",
            ),
            "verify_direct_assess": adapted_task_config(
                strategy,
                "summarization",
                "verify_direct_assess",
                description2,
                source_task_name="verify_direct_assess",
            ),
        }
    if strategy == "analyze_gt_then_validate":
        description1 = render_template(task_description(prompts, dimension, strategy, "analyze_gt"), variables)
        description2 = render_template(
            task_description(prompts, dimension, strategy, "verify_prediction"),
            variables,
        )
        return {
            "analyze_gt": adapted_task_config(strategy, "summarization", "analyze_gt", description1),
            "verify_prediction": adapted_task_config(strategy, "summarization", "verify_prediction", description2),
        }
    raise ValueError(f"Unknown code-summary humanref strategy: {strategy}")


def is_human_written(row: dict[str, Any]) -> bool:
    return str(row.get("generated_by", "")).strip() == HUMAN_WRITTEN


def group_for_row(row: dict[str, Any]) -> str:
    return "human_written" if is_human_written(row) else "model_generated"


def strategies_for_group(group: str) -> list[str]:
    if group == "human_written":
        return list(HUMAN_STRATEGIES)
    if group == "model_generated":
        return list(MODEL_STRATEGIES)
    raise ValueError(f"Unknown code-summary group: {group}")


def variables_for_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "CODE": row.get("input", ""),
        "TEXT": row.get("prediction", ""),
        "GT": row.get("reference", ""),
    }


def read_code_summary_csv_humanref(path: Path, language: str) -> list[dict[str, Any]]:
    df = pd.read_csv(path)
    required = ["target", "summary_postprocessed", "target_id", "generated_by", *DIMENSION_LABEL_COLS.values()]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    human_refs: dict[str, str] = {}
    human_counts = df[df["generated_by"] == HUMAN_WRITTEN].groupby("target_id").size().to_dict()
    duplicate_refs = [str(target_id) for target_id, count in human_counts.items() if int(count) != 1]
    if duplicate_refs:
        raise ValueError(f"{language} has non-unique human_written references for target_id values: {duplicate_refs[:10]}")

    for _, row in df[df["generated_by"] == HUMAN_WRITTEN].iterrows():
        ref = row["summary_postprocessed"]
        if pd.isna(ref):
            raise ValueError(f"Missing human_written summary for {language} target_id={row['target_id']}")
        human_refs[str(row["target_id"])] = str(ref)

    rows: list[dict[str, Any]] = []
    lang_key = language.lower()
    for source_row, row in df.reset_index(drop=True).iterrows():
        comment = row["summary_postprocessed"]
        if pd.isna(comment):
            raise ValueError(f"Missing summary_postprocessed at {language} row {source_row}")
        target_id = str(row["target_id"])
        generated_by = str(row["generated_by"])
        summary_group = "human_written" if generated_by == HUMAN_WRITTEN else "model_generated"
        if summary_group == "model_generated":
            if target_id not in human_refs:
                raise ValueError(f"No human_written reference for {language} target_id={target_id}")
            reference = human_refs[target_id]
            reference_policy = "human_written_reference"
        else:
            reference = ""
            reference_policy = "no_reference_for_human_written"

        rows.append({
            "id": f"code_summarization_{lang_key}_{source_row}",
            "task_type": "summarization",
            "language": language,
            "source_row": int(source_row),
            "target_id": target_id,
            "generated_by": generated_by,
            "summary_group": summary_group,
            "reference_policy": reference_policy,
            "reference_used": bool(reference),
            "input": row["target"],
            "prediction": str(comment),
            "reference": reference,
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
    allowed = strategies_for_group(group_for_row(row))
    if strategy not in allowed:
        raise ValueError(f"{row['id']} with group={group_for_row(row)} only supports {allowed}, got {strategy}")

    prompts = load_prompts()
    variables = variables_for_row(row)
    group = group_for_row(row)
    task_descriptions = task_descriptions_for_strategy(prompts, dimension, strategy, variables, group)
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


def result_to_humanref_dict(result: StrategyResult, dimension: str, source_row: dict[str, Any]) -> dict[str, Any]:
    out = result_to_dict(result)
    out["dimension"] = dimension
    out["language"] = source_row["language"]
    out["target_id"] = source_row["target_id"]
    out["source_row"] = source_row["source_row"]
    out["generated_by"] = source_row["generated_by"]
    out["summary_group"] = source_row["summary_group"]
    out["reference_policy"] = source_row["reference_policy"]
    out["reference_used"] = source_row["reference_used"]
    out["adaptation_notes"] = ADAPTATION_NOTES
    return out


def run_dimension_strategies(
    rows: list[dict[str, Any]],
    output_path: Path,
    dimension: str,
    client: OpenAICompatibleClient,
    strategies: list[str],
    target_min: float = 1.0,
    target_max: float = 5.0,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int | None = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    completed: set[tuple[str, str]] = set()
    if output_path.exists():
        with output_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                outputs.append(item)
                completed.add((str(item.get("id")), str(item.get("strategy"))))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows, 1):
        for strategy in strategies:
            key = (str(row["id"]), strategy)
            if key in completed:
                continue
            print(
                f"[{row['language']} {row['summary_group']} {dimension} "
                f"{index}/{len(rows)}] id={row['id']} strategy={strategy}"
                ,
                flush=True,
            )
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
            item = result_to_humanref_dict(result, dimension, row)
            outputs.append(item)
            completed.add(key)
            with output_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False, default=json_default) + "\n")
    return outputs


def metadata_by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        row["id"]: {
            "id": row["id"],
            "language": row["language"],
            "target_id": row["target_id"],
            "generated_by": row["generated_by"],
            "summary_group": row["summary_group"],
            "reference_policy": row["reference_policy"],
            "reference_used": row["reference_used"],
            "selection_index": False,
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


def write_selected_team(
    path: Path,
    selected_team: dict[str, Any],
    language: str,
    dimension: str,
    summary_group: str,
) -> None:
    data = dict(selected_team)
    data["language"] = language
    data["dimension"] = dimension
    data["summary_group"] = summary_group
    data["available_strategies"] = strategies_for_group(summary_group)
    data["disabled_strategies"] = ["S5"] if summary_group == "model_generated" else ["S1_2", "S3", "S4", "S5"]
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
