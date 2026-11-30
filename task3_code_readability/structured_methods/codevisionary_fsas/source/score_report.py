# SPDX-License-Identifier: MIT
"""CodeVisionary FSAS adapted to CoReEval readability scoring."""

from __future__ import annotations

import copy
import re
from typing import Any

from .prompts import (
    READABILITY_NEGOTIATION_PROMPT,
    READABILITY_REASON_PROMPT,
    READABILITY_REPORT_PROMPT,
)


def extract_readability_score(answer: str | None) -> dict[str, Any]:
    item: dict[str, Any] = {"evaluation_score": None, "evaluation_reason": None}
    if not answer:
        return item

    match = re.search(r"Overall Score:\s*(-?\d+(?:\.\d+)?)", answer, re.IGNORECASE)
    if match:
        score = float(match.group(1))
        if 0 <= score <= 20:
            item["evaluation_score"] = score

    if "Overall Evaluation Reason:" in answer:
        item["evaluation_reason"] = answer.split("Overall Evaluation Reason:", 1)[1].strip()
    elif "Evaluation Reason:" in answer:
        item["evaluation_reason"] = answer.split("Evaluation Reason:", 1)[1].strip()
    return item


def valid_score(score: Any) -> bool:
    try:
        value = float(score)
    except (TypeError, ValueError):
        return False
    return 0 <= value <= 20


class ReadabilityLLMAgent:
    def __init__(self, model: str, temperature: float, llm_client=None) -> None:
        self.model = model
        self.temperature = temperature
        self.messages: list[dict[str, str]] = []
        self.current_message: str | None = None
        self.index: int | None = None
        self.scores: dict[str, Any] | None = None
        self.llm_client = llm_client

    def evaluate(self) -> str:
        response, _ = self.llm_client.chat(self.model, self.messages, self.temperature)
        return response

    def set_scores(self, scores: dict[str, Any]) -> None:
        self.scores = scores


def extract_final_scores(agents: list[ReadabilityLLMAgent]):
    scores_per = []
    score_sum = 0.0
    count = 0

    print("*******************************")
    for agent in agents:
        score = agent.scores["evaluation_score"]
        scores_per.append(score)
        if score is not None:
            score_sum += float(score)
            count += 1

    if count == 0:
        raise ValueError("No valid CodeVisionary readability scores were parsed.")
    return score_sum / count, scores_per


class ReadabilityScoreReporter:
    def __init__(
        self,
        model: str = "gpt-4o-2024-05-13",
        llm_client=None,
        sample_num: int = 3,
        temperature: float = 0.7,
        max_turn: int = 4,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.sample_num = sample_num
        self.max_turn = max_turn
        self.init_prompt = READABILITY_REPORT_PROMPT
        self.llm_client = llm_client
        self.raw_outputs: dict[str, Any] = {
            "initial_reports": [],
            "discussion_reports": [],
            "reason_report": None,
        }
        self.agents = [
            ReadabilityLLMAgent(self.model, self.temperature, self.llm_client)
            for _ in range(self.sample_num)
        ]
        for agent in self.agents:
            agent.index = self.agents.index(agent)

    def run(self, item: dict[str, Any], rubric: str, trajectory=None):
        if trajectory is None:
            trajectory = []
        if "code" not in item:
            raise ValueError("item is required and must contain 'code'.")

        negotiation_prompt = READABILITY_NEGOTIATION_PROMPT.format(rubric=rubric)

        def run_first():
            messages = [
                {"role": "system", "content": self.init_prompt},
                {
                    "role": "user",
                    "content": (
                        f"<CoReEval Readability Rubric>\n{rubric}\n</CoReEval Readability Rubric>\n\n"
                        f"<Java {item['code_type']}>\n{item['code']}\n</Java {item['code_type']}>\n"
                    ),
                },
            ]

            print("***********RUN FIRST***********")

            for idx, agent in enumerate(self.agents):
                print(f"***********{idx}***********")
                agent.messages = copy.deepcopy(messages)
                response = agent.evaluate()
                print(response)
                self.raw_outputs["initial_reports"].append({"judge_id": idx, "response": response})

                scores = extract_readability_score(response)
                agent.set_scores(scores)
                print(agent.scores)

                message = "I have evaluated the readability using the CoReEval rubric and my initial score and reason are as follows:\n"
                message += f'Overall Score: {agent.scores["evaluation_score"]}\n'
                message += f'Overall Evaluation Reason: \n{agent.scores["evaluation_reason"]}\n'
                agent.messages.append({"role": "assistant", "content": message})
                agent.messages.append({
                    "role": "user",
                    "content": negotiation_prompt + f"\n<Role Description>\nYou are the {agent.index}th collaborator.\n</Role Description>",
                })

            for agent in self.agents:
                observation = "###Observation:\n"
                observation += f"<CoReEval Readability Rubric>\n{rubric}\n</CoReEval Readability Rubric>\n"
                for other_agent in self.agents:
                    if other_agent.index != agent.index:
                        observation += f"<Current evaluation of the {other_agent.index}th collaborator>\n"
                        observation += f'The initial score and evaluation reason of the {other_agent.index}th collaborator are as follows:\n'
                        observation += f'Overall Score: {other_agent.scores["evaluation_score"]}\n'
                        observation += f'Overall Evaluation Reason: \n{other_agent.scores["evaluation_reason"]}\n'
                        observation += f"</Current evaluation of the {other_agent.index}th collaborator>\n"
                agent.messages.append({"role": "user", "content": observation})

            initial_score, _ = extract_final_scores(self.agents)
            return initial_score

        def run_discuss():
            def extract_actions(message):
                actions = re.findall(r"### Action:\s*(.*?)\s*(?=###|$)", message or "", re.DOTALL)
                return actions if actions else None

            def fallback_report_action(agent):
                scores = extract_readability_score(agent.current_message)
                if scores["evaluation_score"] is None:
                    return None
                current_score = agent.scores["evaluation_score"]
                if current_score is not None and float(scores["evaluation_score"]) == float(current_score):
                    return f'Maintain "{scores["evaluation_reason"] or "Maintaining the same score based on the rubric."}"'
                return f'Change {scores["evaluation_score"]} "{scores["evaluation_reason"] or "Updated score based on the rubric."}"'

            inter_scores_list = []
            inter_scores_per_list = []
            for turn in range(self.max_turn):
                print("***********RUN DISCUSS***********")
                print(f"**********************{turn}**********************")
                same_flag = True
                maintain_flag = True

                inter_score, scores_per = extract_final_scores(self.agents)
                inter_scores_list.append(inter_score)
                inter_scores_per_list.append(scores_per)

                for idx, agent in enumerate(self.agents):
                    print(f"***********{idx}***********")
                    response = agent.evaluate()
                    print(response)
                    agent.current_message = response
                    self.raw_outputs["discussion_reports"].append({"turn": turn, "judge_id": idx, "response": response})

                for idx, agent in enumerate(self.agents):
                    print(f"***********{idx}***********")
                    actions = extract_actions(agent.current_message)
                    if not actions:
                        fallback_action = fallback_report_action(agent)
                        if fallback_action:
                            actions = [fallback_action]

                    print(actions)
                    if not actions:
                        continue
                    for action in actions:
                        action = action.strip().strip('"')
                        if action.startswith("Maintain"):
                            continue
                        if action.startswith("Change"):
                            maintain_flag = False
                            parts = action.split()
                            evaluation_score = float(parts[1])
                            if not valid_score(evaluation_score):
                                continue
                            evaluation_reason = " ".join(parts[2:])
                            agent.set_scores({
                                "evaluation_score": evaluation_score,
                                "evaluation_reason": evaluation_reason,
                            })
                        elif action.startswith("Agree"):
                            parts = action.split()
                            critiqued_agent_id = int(parts[1])
                            agree_content = " ".join(parts[2:])
                            self.agents[critiqued_agent_id].messages.append({
                                "role": "user",
                                "content": (
                                    f"### Observation: The {agent.index}th collaborator agreed with your score and reasoning. "
                                    f"The agreement content is as follows: {agree_content}\n\n"
                                    f"<CoReEval Readability Rubric>\n{rubric}\n</CoReEval Readability Rubric>"
                                ),
                            })
                        elif action.startswith("Query"):
                            maintain_flag = False
                            parts = action.split()
                            critiqued_agent_id = int(parts[1])
                            query_content = " ".join(parts[2:])
                            self.agents[critiqued_agent_id].messages.append({
                                "role": "user",
                                "content": (
                                    f"### Observation: The {agent.index}th collaborator requested clarification or further justification. "
                                    f"Please use the rubric to decide whether to maintain or change your score. "
                                    f"The query content is as follows: {query_content}\n\n"
                                    f"<CoReEval Readability Rubric>\n{rubric}\n</CoReEval Readability Rubric>"
                                ),
                            })
                        elif action.startswith("Disagree"):
                            maintain_flag = False
                            parts = action.split()
                            critiqued_agent_id = int(parts[1])
                            disagree_content = " ".join(parts[2:])
                            self.agents[critiqued_agent_id].messages.append({
                                "role": "user",
                                "content": (
                                    f"### Observation: The {agent.index}th collaborator disagreed with your score and reasoning. "
                                    f"Please review the disagreement using the rubric and decide whether to maintain or change your score. "
                                    f"The disagreement content is as follows: {disagree_content}\n\n"
                                    f"<CoReEval Readability Rubric>\n{rubric}\n</CoReEval Readability Rubric>"
                                ),
                            })
                        elif action.startswith("Withdraw"):
                            continue

                        print(agent.scores)

                evaluation_scores = [
                    float(agent.scores["evaluation_score"])
                    for agent in self.agents
                    if valid_score(agent.scores["evaluation_score"])
                ]
                if len(evaluation_scores) != len(self.agents):
                    same_flag = False
                    maintain_flag = False
                    continue
                print(evaluation_scores)
                if len(set(evaluation_scores)) > 1:
                    same_flag = False

                if same_flag or maintain_flag:
                    break

                for agent in self.agents:
                    message = f"This is {turn}th round of the negotiation process. Up to this round, my current score and evaluation reason are as follows:\n"
                    message += f'Overall Score: {agent.scores["evaluation_score"]}\n'
                    message += f'Overall Evaluation Reason: \n{agent.scores["evaluation_reason"]}\n'
                    message += f"Besides, I have performed the actions in this round: {agent.current_message}\n"
                    agent.messages.append({"role": "assistant", "content": message})

                for agent in self.agents:
                    observation = f"###Observation:\nThis is {turn}th round of the negotiation process.\n"
                    observation += f"<CoReEval Readability Rubric>\n{rubric}\n</CoReEval Readability Rubric>\n"
                    for other_agent in self.agents:
                        if other_agent.index != agent.index:
                            observation += f"<Current evaluation of the {other_agent.index}th collaborator>\n"
                            observation += f"Up to this round, the score and evaluation reason of the {other_agent.index}th collaborator are as follows:\n"
                            observation += f'Overall Score: {other_agent.scores["evaluation_score"]}\n'
                            observation += f'Overall Evaluation Reason: \n{other_agent.scores["evaluation_reason"]}\n'
                            observation += f"</Current evaluation of the {other_agent.index}th collaborator>\n"
                            observation += f"Besides, the {other_agent.index}th collaborator performed the actions: {other_agent.current_message}\n"
                    agent.messages.append({"role": "user", "content": observation})

            final_score, scores_per = extract_final_scores(self.agents)
            inter_scores_list.append(final_score)
            inter_scores_per_list.append(scores_per)
            return final_score, scores_per, inter_scores_list, inter_scores_per_list

        def run_reason(final_score):
            messages = [
                {"role": "system", "content": READABILITY_REASON_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"<CoReEval Readability Rubric>\n{rubric}\n</CoReEval Readability Rubric>\n\n"
                        f"<Java {item['code_type']}>\n{item['code']}\n</Java {item['code_type']}>\n"
                    ),
                },
                {"role": "user", "content": f"After discussion and negotiation between collaborators, the overall readability score is {final_score}."},
            ]
            reasons = "Below are the rubric-grounded evaluation reasons of different collaborators:\n"
            for agent in self.agents:
                reasons += f"<The {agent.index}th collaborator>\n"
                reasons += f'Overall Score: {agent.scores["evaluation_score"]}\n'
                reasons += f'{agent.scores["evaluation_reason"]}\n'
                reasons += f"</The {agent.index}th collaborator>\n"
            messages.append({"role": "user", "content": reasons})
            evaluater_answer, _ = self.llm_client.chat(self.model, messages)
            report = evaluater_answer.strip()
            self.raw_outputs["reason_report"] = report
            return report

        initial_score = run_first()
        final_score, final_scores, inter_scores_list, inter_scores_per_list = run_discuss()
        overall_report = run_reason(final_score)
        return trajectory, final_score, overall_report, final_scores, inter_scores_list, inter_scores_per_list, initial_score
