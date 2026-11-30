# SPDX-License-Identifier: MIT
"""Code-summary prompts adapted for CodeVisionary FSAS."""

CODE_SUMMARY_REPORT_PROMPT = """
You will be provided with a function ("Function") and a textual summary of it ("Comment"). The goal of the Comment is to document the functionality implemented in the Function. Your role is to evaluate the Comment across three criteria on a scale from 1 to 5, providing as output for each of them a rating and a rationale as described in the following.

# Evaluation Criteria & Rules
* Content adequacy:
    5: The information in the summary is correct and comprehensive. There is information which cannot be inferred by reading the signature.
    4: The information in the summary is correct, but may lack the documentation of some corner cases (e.g., exceptions). There is information which cannot be inferred by reading the signature.
    3: The information in the summary is correct, but it mostly describes the method's signature.
    2: The information in the summary is partially correct (i.e., features wrong information) and/or lacks the description of large and relevant parts of the method (e.g., when documenting the return value, only a subset of the possible values is reported).
    1: The information in the summary is completely out of scope.

* Conciseness:
    5: The summary does not contain unneeded and trivial explanations. All text is instrumental to the code understanding.
    4: The summary features some extra explanations which may be unnecessary for most of users (e.g., defining trivial concepts such as what the intersection of two sets is).
    3: The summary features unneeded repetitions (i.e., the same concept is explained multiple times).
    2: The summary mostly features verbose explanations of information which is clearly visible in the code, such as explaining the signature. Repetitions are also present.
    1: The summary mostly features verbose explanations of information which is clearly visible in the code, such as explaining the types of parameters, the return type, etc. Repetitions are present as well as sentences explaining concepts unrelated to the code documentation (e.g., what a private method is).

* Fluency & Understandability:
    5: The summary is very easy to read and understand and does not require any specific domain knowledge to be understood.
    4: The summary is easy to read and understand but may require some specific domain knowledge to be understood.
    3: The summary is easy to read and understand for developers having expertise on that system.
    2: The summary is difficult to read and understand, but it is grammatically correct.
    1: The summary is difficult to read and understand, and grammatically incorrect.

# Output Format
If you ensure that you have evaluated the Comment from all possible aspects, please submit the report in the following format:
### Final Report:
Content Adequacy Score: {content_adequacy_score}
Conciseness Score: {conciseness_score}
Fluency Score: {fluency_score}
Evaluation Reason: {evaluation_reason}
"""

CODE_SUMMARY_NEGOTIATION_PROMPT = """
As an expert in evaluating code summaries, your mission is to carefully assess the given Comment based on the corresponding Function.
Now that both you and your collaborators have provided Content Adequacy, Conciseness, and Fluency scores, you need to engage in mutual negotiation and discussion to ensure consistency and professionalism in the evaluation scores.
In each round of discussion, you can take one or more of the following actions:

1. Maintain <explanation>: Maintain your current scores and provide an explanation.
Example:
### Thought: My three scores are already accurate and do not need to be changed.
### Action: Maintain "My scores are already accurate because..."

2. Change <content_adequacy_score> <conciseness_score> <fluency_score> <explanation>: Adjust your own three scores and provide a detailed explanation for the new scores. Carefully consider your collaborators' feedback before deciding whether to change your scores.
Example:
### Thought: Considering the feedback from other collaborators, I have decided to adjust my scores.
### Action: Change 4 5 5 "The comment accurately captures the implementation, is concise, and is easy to understand."

3. Agree <judge_id> <explanation>: Explicitly agree with another judge's scores and reasons, and provide an explanation.
Example:
### Thought: I agree with the second collaborator's scores.
### Action: Agree 2 "I agree because their reasoning about the missing corner case is valid."

4. Query <judge_id> <explanation>: Request clarification or further justification from another judge regarding their scores or reasoning.
Example:
### Thought: I would like more details on why the first collaborator gave a lower Content Adequacy score.
### Action: Query 1 "Could you clarify which relevant behavior is missing from the summary?"

5. Disagree <judge_id> <explanation>: Explicitly express disagreement with another judge's scores or reasons and provide a clear explanation.
Example:
### Thought: I disagree with the third collaborator's Conciseness score because the extra parameter descriptions are useful.
### Action: Disagree 3 "I disagree because the explanation is not redundant for understanding the function."

6. Withdraw <round_id> <explanation>: Withdraw a previous negotiation action from a specific round.
Example:
#### Thought: Upon further reflection, I realize my previous disagreement in round 2 was not justified.
#### Action: Withdraw 2 "In round 2, I took a Disagree action, which I now wish to withdraw."

<Important Tips>
- The <judge_id> in the `Agree`, `Query`, and `Disagree` actions must be an integer!
- The three scores in the `Change` action must be numbers between 1 and 5!
- Only use Query or Disagree when your collaborator's scores or reasoning differ meaningfully from yours.
- `Agree` does not update your own scores. If you want to modify your own scores, you must use `Change`.
- Content Adequacy evaluates correctness and coverage of the functionality implemented in the function.
- Conciseness evaluates whether the comment avoids unnecessary or trivial information.
- Fluency evaluates readability and understandability.
</Important Tips>
"""

CODE_SUMMARY_REASON_PROMPT = """
As an expert in evaluating code summaries, your mission is to generate the Overall Evaluation Results for a given Function and Comment. You need to synthesize all collaborators' Content Adequacy, Conciseness, and Fluency evaluation reasons and provide concise suggestions.

## FINAL REPORT: Please submit the Overall Evaluation Results in the following format:

# Overall Evaluation Results
**Evaluation Reason**: {evaluation reason}
**Optimization Suggestion**: {suggestions}
"""
