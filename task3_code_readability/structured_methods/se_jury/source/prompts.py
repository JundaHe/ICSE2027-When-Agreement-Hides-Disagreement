# SPDX-License-Identifier: MIT
"""CoReEval readability prompts for the SE-Jury no-reference adaptation."""

from __future__ import annotations


JAVA_CODE_RUBRIC = """CoReEval Java code readability criteria:
1. Code Structure: logical vs. tangled.
2. Nesting: flat vs. deeply nested.
3. Understandable Goal: clear vs. ambiguous.
4. Code Length: concise vs. unnecessarily long.
5. Inline Actions: one action per line vs. multiple.
6. Reading Flow: natural vs. disorganized."""

JAVA_TEST_RUBRIC = """CoReEval Java test code readability criteria:
1. Test Structure: Arrange-Act-Assert clearly applied.
2. Test Names: descriptive, standardized naming.
3. Assertions: clear, readable, well-positioned.
4. Test Code Size: compact, avoiding verbosity.
5. Test Purpose Clarity: clear, distinct testing intent.
6. Fixture Simplicity: lightweight, understandable setup code."""

ADAPTATION_NOTES = [
    "CoReEval Scalabrino has no reference text, so only no-reference SE-Jury strategies S1_1 and S2 are enabled.",
    "No 20-sample strategy/team selection is used; the final score is the average of S1_1 and S2 for every sample.",
    "Strategy execution uses the source-aligned CrewAI Agent/Task/Crew sequential flow with context=[previous_task] for S2.",
    "Each strategy outputs a 0-100 score using SE-Jury's [END] parsing convention, then maps to CoReEval's 1-5 scale.",
]


def rubric_for(code_type: str) -> str:
    normalized = code_type.lower()
    if normalized == "code":
        return JAVA_CODE_RUBRIC
    if normalized == "test":
        return JAVA_TEST_RUBRIC
    raise ValueError(f"Unsupported code_type: {code_type}")


def direct_assess_prompt(code: str, code_type: str) -> str:
    rubric = rubric_for(code_type)
    task_label = "Java test code" if code_type.lower() == "test" else "Java source code"
    return f"""You will be given {task_label}, and your task is to rate its readability.

Readability (0-100) - Human-aligned readability quality of the code under the CoReEval rubric.
- A score of 100 means the code is highly readable under every rubric criterion.
- A score of 80 means the code is mostly readable with only minor issues.
- A score of 50 means the code is moderately readable but has clear weaknesses.
- A score of 20 means the code is difficult to read under several rubric criteria.
- A score of 0 means the code is unreadable.

Evaluation Criteria -
{rubric}

Evaluation Steps -
1. Read the code carefully.
2. Evaluate readability using every CoReEval criterion above.
3. Assign a final score for Readability on a scale of 0 to 100, where 0 is the lowest and 100 is the highest.

Code -

'{code}'

Please reply the final score first using [END] as delimiter, and then explain short reasons if you want.
Readability (scores ONLY) -
"""


def verify_prompt(code: str, code_type: str) -> str:
    rubric = rubric_for(code_type)
    task_label = "Java test code" if code_type.lower() == "test" else "Java source code"
    return f"""Verify the previous readability evaluation score and the corresponding reason.

Now your task is to recheck whether the previous reason and score are proper under the CoReEval rubric.

Evaluation Criteria -
{rubric}

Code -

'{code}'

Please adjust the score according to the following criteria.
- If a bad reason about the {task_label} is validated to be false under the rubric, please increase the score a bit.
- If a good reason about the {task_label} is validated to be false under the rubric, please decrease the score a bit.
- If a reason is validated to be true under the rubric, then please do not change the score because of this reason.

Please only validate the previous score and reason. Do not introduce reference-based criteria because this dataset has no reference.
Please reply your adjusted score first using [END] as delimiter, and then explain short reasons if you want.

Adjusted Readability Score:
"""
