# SPDX-License-Identifier: MIT
"""Export final per-judge What/Why scores from adapted CodeVisionary FSAS results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Export final per-judge What/Why scores.")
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
                "judge_0_what": judge_scores[0].get("what_score") if len(judge_scores) > 0 else None,
                "judge_0_why": judge_scores[0].get("why_score") if len(judge_scores) > 0 else None,
                "judge_1_what": judge_scores[1].get("what_score") if len(judge_scores) > 1 else None,
                "judge_1_why": judge_scores[1].get("why_score") if len(judge_scores) > 1 else None,
                "judge_2_what": judge_scores[2].get("what_score") if len(judge_scores) > 2 else None,
                "judge_2_why": judge_scores[2].get("why_score") if len(judge_scores) > 2 else None,
                "average_what": item.get("average_what_score"),
                "average_why": item.get("average_why_score"),
            }
            rows.append(row)

    fieldnames = [
        "id",
        "judge_0_what",
        "judge_0_why",
        "judge_1_what",
        "judge_1_why",
        "judge_2_what",
        "judge_2_why",
        "average_what",
        "average_why",
    ]
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()
