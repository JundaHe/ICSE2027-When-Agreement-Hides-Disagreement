# SPDX-License-Identifier: MIT
"""CLI for CodeVisionary FSAS adapted to code-summary scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..llm_client import OpenAICompatibleClient
from ..original_fsas.run_judge import iter_jsonl, read_existing_ids
from .score_report import CodeSummaryScoreReporter


ADAPTATION_NOTES = [
    "CodeVisionary FSAS multi-judge negotiation is retained.",
    "The scoring dimensions are adapted to the code-summary task's Content Adequacy, Conciseness, and Fluency criteria.",
    "The detailed rubric is based on the zero-shot judge prompt used for the single-model code-summarization runs.",
    "The original JSON output format is adapted to FSAS text format only to support CodeVisionary-style negotiation parsing.",
    "This is not the code-summary paper's independent evaluator baseline; it is CodeVisionary FSAS on the code-summary task.",
    "Default temperature is 0.25 for consistency with the commit-message adaptation runs.",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run CodeVisionary FSAS with code-summary scoring.")
    parser.add_argument("--input", default="codevisionary_fsas/inputs/code_summarization_all.jsonl", help="Input JSONL file.")
    parser.add_argument(
        "--output",
        default="codevisionary_fsas/results/code_summarization_all_codevisionary_fsas_codesummary_gpt5.4mini.jsonl",
        help="Output JSONL file.",
    )
    parser.add_argument("--model", default="openai/gpt-5.4-mini", help="OpenAI-compatible model name.")
    parser.add_argument("--api-key", default=None, help="API key. Defaults to OPENAI_API_KEY.")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL. Defaults to OPENAI_BASE_URL.")
    parser.add_argument("--id-col", default="id", help="Input id field.")
    parser.add_argument("--task-col", default="question", help="Input function/task field.")
    parser.add_argument("--answer-col", default="response", help="Input generated summary/comment field.")
    parser.add_argument("--language-col", default="language", help="Optional input language field.")
    parser.add_argument("--sample-num", type=int, default=3, help="Number of CodeVisionary judges.")
    parser.add_argument("--temperature", type=float, default=0.25, help="Judge temperature.")
    parser.add_argument("--max-round", type=int, default=4, help="Maximum negotiation rounds.")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max completion tokens per LLM call.")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N examples.")
    return parser.parse_args()


def extract_function_text(task_text: str) -> str:
    marker = "# Function"
    if marker in task_text:
        return task_text.split(marker, 1)[1].strip()
    return task_text.strip()


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    llm_client = OpenAICompatibleClient(
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        max_tokens=args.max_tokens,
    )

    rows = iter_jsonl(input_path)
    if args.limit is not None:
        rows = list(rows)[: args.limit]

    existing_ids = read_existing_ids(output_path)
    mode = "a" if existing_ids else "w"

    with output_path.open(mode, encoding="utf-8") as out:
        for idx, row in enumerate(rows):
            item = {
                "id": row.get(args.id_col, idx),
                "query": extract_function_text(row[args.task_col]),
                "answer": row[args.answer_col],
            }
            if item["id"] in existing_ids:
                print(f"Skipping existing id: {item['id']}")
                continue
            reporter = CodeSummaryScoreReporter(
                model=args.model,
                llm_client=llm_client,
                sample_num=args.sample_num,
                temperature=args.temperature,
                max_turn=args.max_round,
            )
            (
                trajectory,
                average_content_adequacy_score,
                average_conciseness_score,
                average_fluency_score,
                final_content_adequacy_scores,
                final_conciseness_scores,
                final_fluency_scores,
                overall_report,
                inter_content_adequacy_scores_list,
                inter_conciseness_scores_list,
                inter_fluency_scores_list,
            ) = reporter.run(item=item, trajectory=[])
            record = {
                "id": item["id"],
                "language": row.get(args.language_col),
                "judge_scores": [agent.scores for agent in reporter.agents],
                "final_content_adequacy_scores": final_content_adequacy_scores,
                "final_conciseness_scores": final_conciseness_scores,
                "final_fluency_scores": final_fluency_scores,
                "average_content_adequacy_score": average_content_adequacy_score,
                "average_conciseness_score": average_conciseness_score,
                "average_fluency_score": average_fluency_score,
                "overall_report": overall_report,
                "inter_content_adequacy_scores_list": inter_content_adequacy_scores_list,
                "inter_conciseness_scores_list": inter_conciseness_scores_list,
                "inter_fluency_scores_list": inter_fluency_scores_list,
                "raw_outputs": reporter.raw_outputs,
                "adaptation_notes": ADAPTATION_NOTES,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
