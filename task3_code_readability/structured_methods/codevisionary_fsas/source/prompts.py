# SPDX-License-Identifier: MIT
"""Prompts for CodeVisionary FSAS on CoReEval readability."""

JAVA_CODE_RUBRIC = """CoReEval Java code readability criteria:
1. Code Structure: logical vs. tangled.
2. Nesting: flat vs. deeply nested.
3. Understandable Goal: clear vs. ambiguous.
4. Code Length: concise vs. unnecessarily long.
5. Inline Actions: one action per line vs. multiple.
6. Reading Flow: natural vs. disorganized.

Evaluate readability on a 0-20 scale, where 0 is unreadable and 20 is highly readable."""

JAVA_TEST_RUBRIC = """CoReEval Java test code readability criteria:
1. Test Structure: Arrange-Act-Assert clearly applied.
2. Test Names: descriptive, standardized naming.
3. Assertions: clear, readable, well-positioned.
4. Test Code Size: compact, avoiding verbosity.
5. Test Purpose Clarity: clear, distinct testing intent.
6. Fixture Simplicity: lightweight, understandable setup code.

Evaluate readability on a 0-20 scale, where 0 is unreadable and 20 is highly readable."""

READABILITY_REPORT_PROMPT = """You are an experienced senior software engineer evaluating Java code readability.
You must evaluate the provided code only by the CoReEval readability rubric supplied in the user message.
Assign one overall readability score from 0 to 20.

# Output Format
If you have evaluated the code using every rubric criterion, submit the report in exactly this format:
### Final Report:
Overall Score: {overall_score}
Overall Evaluation Reason: {evaluation_reason}

The score must be a number from 0 to 20. The reason must explicitly cite the rubric criteria."""

READABILITY_NEGOTIATION_PROMPT = """As an expert in evaluating Java readability, your mission is to reassess the same code with your collaborators.
Every negotiation action must be grounded in the CoReEval readability rubric below, not in subjective agreement alone.
You are now in the negotiation phase. Do not submit a new final report in this phase.

<CoReEval Readability Rubric>
{rubric}
</CoReEval Readability Rubric>

Now that both you and your collaborators have provided overall readability scores, engage in mutual negotiation and discussion to ensure consistency and professionalism in the evaluation scores.
In each round of discussion, you can take one or more of the following actions:

1. Maintain <explanation>: Maintain your current score and provide an explanation based on the rubric.
Example:
### Thought: My score remains accurate under the rubric.
### Action: Maintain "My score remains accurate because the code has clear structure but excessive nesting."

2. Change <overall_score> <explanation>: Adjust your own score and provide a detailed rubric-grounded explanation.
Example:
### Thought: Considering the collaborators' feedback, the nesting penalty should be stronger.
### Action: Change 12 "The code structure is understandable, but deep nesting and dense inline actions reduce readability."

3. Agree <judge_id> <explanation>: Explicitly agree with another judge's score and reason using the rubric.
Example:
### Thought: I agree with collaborator 2's nesting assessment.
### Action: Agree 2 "I agree because their point about deeply nested control flow follows the Nesting criterion."

4. Query <judge_id> <explanation>: Request rubric-based clarification from another judge.
Example:
### Thought: I need clarification about the collaborator's Code Length assessment.
### Action: Query 1 "Could you clarify which lines are unnecessarily long under the Code Length criterion?"

5. Disagree <judge_id> <explanation>: Disagree with another judge's score or reason using the rubric.
Example:
### Thought: I disagree with collaborator 0's high score.
### Action: Disagree 0 "I disagree because the Reading Flow is disorganized despite descriptive names."

6. Withdraw <round_id> <explanation>: Withdraw a previous negotiation action from a specific round.
Example:
### Thought: My previous disagreement was too strong after rereading the rubric.
### Action: Withdraw 2 "I withdraw the round 2 disagreement."

<Important Tips>
- Respond only with one or more `### Thought:` and `### Action:` blocks.
- Do not use `### Final Report:` during negotiation.
- The <judge_id> in Agree, Query, and Disagree actions must be an integer.
- The score in Change must be a number from 0 to 20.
- Only use Query or Disagree when your collaborator's score or reasoning differs meaningfully from yours.
- Agree does not update your own score. If you want to modify your score, use Change.
- Each Maintain, Change, Agree, Query, or Disagree explanation must cite at least one rubric criterion.
</Important Tips>"""

READABILITY_REASON_PROMPT = """As an expert in evaluating Java readability, generate the final overall evaluation for the given code.
Synthesize all collaborators' rubric-grounded evaluation reasons.

## FINAL REPORT
# Overall Evaluation Results
**Evaluation Reason**: {evaluation_reason}
**Optimization Suggestion**: {suggestions}"""


def rubric_for(code_type: str) -> str:
    normalized = code_type.lower()
    if normalized == "test":
        return JAVA_TEST_RUBRIC
    if normalized == "code":
        return JAVA_CODE_RUBRIC
    raise ValueError(f"Unsupported code_type: {code_type}")
