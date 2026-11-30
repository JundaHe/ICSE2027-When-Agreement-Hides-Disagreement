# SPDX-License-Identifier: MIT
"""Export final per-judge code-summary scores from adapted CodeVisionary FSAS results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Export final per-judge code-summary scores.")
    parser.add_argument("--input", required=True, help="Input JSONL result.")
    parser.add_argument("--output", required=True, help="Output CSV path.")
    return parser.parse_args()


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            judge_scores = item.get("judge_scores", [])
            row = {
                "id": item.get("id"),
                "language": item.get("language"),
                "judge_0_content_adequacy": judge_scores[0].get("content_adequacy_score") if len(judge_scores) > 0 else None,
                "judge_0_conciseness": judge_scores[0].get("conciseness_score") if len(judge_scores) > 0 else None,
                "judge_0_fluency": judge_scores[0].get("fluency_score") if len(judge_scores) > 0 else None,
                "judge_1_content_adequacy": judge_scores[1].get("content_adequacy_score") if len(judge_scores) > 1 else None,
                "judge_1_conciseness": judge_scores[1].get("conciseness_score") if len(judge_scores) > 1 else None,
                "judge_1_fluency": judge_scores[1].get("fluency_score") if len(judge_scores) > 1 else None,
                "judge_2_content_adequacy": judge_scores[2].get("content_adequacy_score") if len(judge_scores) > 2 else None,
                "judge_2_conciseness": judge_scores[2].get("conciseness_score") if len(judge_scores) > 2 else None,
                "judge_2_fluency": judge_scores[2].get("fluency_score") if len(judge_scores) > 2 else None,
                "average_content_adequacy": item.get("average_content_adequacy_score"),
                "average_conciseness": item.get("average_conciseness_score"),
                "average_fluency": item.get("average_fluency_score"),
            }
            rows.append(row)

    fieldnames = [
        "id",
        "language",
        "judge_0_content_adequacy",
        "judge_0_conciseness",
        "judge_0_fluency",
        "judge_1_content_adequacy",
        "judge_1_conciseness",
        "judge_1_fluency",
        "judge_2_content_adequacy",
        "judge_2_conciseness",
        "judge_2_fluency",
        "average_content_adequacy",
        "average_conciseness",
        "average_fluency",
    ]
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()
