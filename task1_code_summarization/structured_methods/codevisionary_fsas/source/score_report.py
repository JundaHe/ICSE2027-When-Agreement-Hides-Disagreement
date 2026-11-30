# SPDX-License-Identifier: MIT
"""CodeVisionary FSAS adapted to code-summary CA/Conciseness/Fluency scoring."""

from __future__ import annotations

import copy
import re
from typing import Any

from .prompts import (
    CODE_SUMMARY_NEGOTIATION_PROMPT,
    CODE_SUMMARY_REASON_PROMPT,
    CODE_SUMMARY_REPORT_PROMPT,
)


def extract_code_summary_scores(answer):
    item = {}
    ca_match = re.search(r'Content Adequacy Score:\s*(\d+(?:\.\d+)?)', answer, re.IGNORECASE)
    conciseness_match = re.search(r'Conciseness Score:\s*(\d+(?:\.\d+)?)', answer, re.IGNORECASE)
    fluency_match = re.search(r'(?:Fluency(?:\s*&\s*Understandability)? Score):\s*(\d+(?:\.\d+)?)', answer, re.IGNORECASE)
    item['content_adequacy_score'] = float(ca_match.group(1)) if ca_match else None
    item['conciseness_score'] = float(conciseness_match.group(1)) if conciseness_match else None
    item['fluency_score'] = float(fluency_match.group(1)) if fluency_match else None

    if 'Evaluation Reason:' in answer:
        item['evaluation_reason'] = answer.split('Evaluation Reason:', 1)[1].strip()
    else:
        item['evaluation_reason'] = None
    return item


class CodeSummaryLLMAgent:
    def __init__(self, model, temperature, llm_client=None):
        self.model = model
        self.temperature = temperature
        self.messages = []
        self.current_message = None
        self.index = None
        self.scores = None
        self.llm_client = llm_client

    def evaluate(self):
        response, _ = self.llm_client.chat(self.model, self.messages, self.temperature)
        return response

    def set_scores(self, scores):
        self.scores = scores


def extract_final_code_summary_scores(agents):
    content_adequacy_scores = []
    conciseness_scores = []
    fluency_scores = []
    sums = {
        'content_adequacy_score': 0,
        'conciseness_score': 0,
        'fluency_score': 0,
    }
    nums = {
        'content_adequacy_score': 0,
        'conciseness_score': 0,
        'fluency_score': 0,
    }

    print('*******************************')
    for agent in agents:
        content_adequacy_score = agent.scores['content_adequacy_score']
        conciseness_score = agent.scores['conciseness_score']
        fluency_score = agent.scores['fluency_score']
        content_adequacy_scores.append(content_adequacy_score)
        conciseness_scores.append(conciseness_score)
        fluency_scores.append(fluency_score)
        for key, value in agent.scores.items():
            if key in sums and value != None:
                sums[key] += value
                nums[key] += 1

    average_content_adequacy_score = sums['content_adequacy_score'] / nums['content_adequacy_score']
    average_conciseness_score = sums['conciseness_score'] / nums['conciseness_score']
    average_fluency_score = sums['fluency_score'] / nums['fluency_score']
    return (
        average_content_adequacy_score,
        average_conciseness_score,
        average_fluency_score,
        content_adequacy_scores,
        conciseness_scores,
        fluency_scores,
    )


class CodeSummaryScoreReporter:
    def __init__(
        self,
        model="gpt-4o-2024-05-13",
        llm_client=None,
        sample_num=3,
        temperature=0.25,
        max_turn=4,
    ):
        self.model = model
        self.temperature = temperature
        self.sample_num = sample_num
        self.max_turn = max_turn
        self.init_prompt = CODE_SUMMARY_REPORT_PROMPT
        self.llm_client = llm_client
        self.raw_outputs: dict[str, Any] = {
            "initial_reports": [],
            "discussion_reports": [],
            "reason_report": None,
        }
        self.agents = [
            CodeSummaryLLMAgent(self.model, self.temperature, self.llm_client)
            for _ in range(self.sample_num)
        ]
        for agent in self.agents:
            agent.index = self.agents.index(agent)

    def run(self, item=None, trajectory=None):
        if trajectory is None:
            trajectory = []
        if item is None:
            raise ValueError("item is required and must contain 'query' and 'answer'.")

        def run_first():
            messages = []
            system_message = {"role": "system", "content": self.init_prompt}
            user_message = {
                "role": "user",
                "content": (
                    f"# Function\n{item['query']}\n\n"
                    f"# Comment\n{item['answer']}\n"
                ),
            }
            messages.extend([system_message, user_message])

            print('***********RUN FIRST***********')

            for idx, agent in enumerate(self.agents):
                print(f'***********{idx}***********')
                agent.messages = copy.deepcopy(messages)
                response = agent.evaluate()
                print(response)
                self.raw_outputs["initial_reports"].append({"judge_id": idx, "response": response})

                scores = extract_code_summary_scores(response)
                agent.set_scores(scores)
                print(agent.scores)

                message = "I have evaluated the code summary and my initial scores and evaluation reason are as follows:\n"
                message += f'Content Adequacy Score: {agent.scores["content_adequacy_score"]}\n'
                message += f'Conciseness Score: {agent.scores["conciseness_score"]}\n'
                message += f'Fluency Score: {agent.scores["fluency_score"]}\n'
                message += f'Evaluation Reason: \n{agent.scores["evaluation_reason"]}\n'
                self_message = {"role": "assistant", "content": message}
                agent.messages.append(self_message)

                self_message = {
                    "role": "user",
                    "content": CODE_SUMMARY_NEGOTIATION_PROMPT + f"<Role Description>\n You are the {agent.index}th collaborator! \n</Role Description>",
                }
                agent.messages.append(self_message)

            for agent in self.agents:
                response = '###Observation: \n'
                for other_agent in self.agents:
                    if other_agent.index != agent.index:
                        response += f'<Current evaluation of the {other_agent.index}th collaborator>\n'
                        response += f'The initial scores and evaluation reason of the {other_agent.index}th collaborator are as follows:\n'
                        response += f'Content Adequacy Score: {other_agent.scores["content_adequacy_score"]}\n'
                        response += f'Conciseness Score: {other_agent.scores["conciseness_score"]}\n'
                        response += f'Fluency Score: {other_agent.scores["fluency_score"]}\n'
                        response += f'Evaluation Reason: \n{other_agent.scores["evaluation_reason"]}\n'
                        response += f'</Current evaluation of the {other_agent.index}th collaborator>\n'
                agent.messages.append({"role": "user", "content": response})

            (
                average_content_adequacy_score,
                average_conciseness_score,
                average_fluency_score,
                content_adequacy_scores,
                conciseness_scores,
                fluency_scores,
            ) = extract_final_code_summary_scores(self.agents)
            return average_content_adequacy_score, average_conciseness_score, average_fluency_score

        def run_discuss():
            def extract_actions(message):
                actions = re.findall(r'### Action:\s*(.*?)\s*(?=###|$)', message, re.DOTALL)
                return actions if actions else None

            inter_content_adequacy_scores_list = []
            inter_conciseness_scores_list = []
            inter_fluency_scores_list = []
            for turn in range(self.max_turn):
                print('***********RUN DISCUSS***********')
                print(f'**********************{turn}**********************')
                same_flag = True
                maintain_flag = True

                (
                    average_content_adequacy_score,
                    average_conciseness_score,
                    average_fluency_score,
                    content_adequacy_scores,
                    conciseness_scores,
                    fluency_scores,
                ) = extract_final_code_summary_scores(self.agents)
                inter_content_adequacy_scores_list.append(content_adequacy_scores)
                inter_conciseness_scores_list.append(conciseness_scores)
                inter_fluency_scores_list.append(fluency_scores)

                for idx, agent in enumerate(self.agents):
                    print(f'***********{idx}***********')
                    response = agent.evaluate()
                    print(response)
                    agent.current_message = response
                    self.raw_outputs["discussion_reports"].append({"turn": turn, "judge_id": idx, "response": response})

                for idx, agent in enumerate(self.agents):
                    print(f'***********{idx}***********')
                    actions = extract_actions(agent.current_message)

                    print(actions)
                    if not actions:
                        continue
                    for action in actions:
                        if action.startswith("Maintain"):
                            continue
                        elif action.startswith("Change"):
                            maintain_flag = False
                            parts = action.split()
                            content_adequacy_score = float(parts[1])
                            conciseness_score = float(parts[2])
                            fluency_score = float(parts[3])
                            evaluation_reason = " ".join(parts[4:])
                            scores = {
                                'content_adequacy_score': content_adequacy_score,
                                'conciseness_score': conciseness_score,
                                'fluency_score': fluency_score,
                                'evaluation_reason': evaluation_reason,
                            }
                            agent.set_scores(scores)
                        elif action.startswith("Agree"):
                            parts = action.split()
                            critiqued_agent_id = int(parts[1])
                            agree_content = " ".join(parts[2:])
                            critiqued_agent = self.agents[critiqued_agent_id]
                            critiqued_agent.messages.append({
                                "role": "user",
                                "content": f"### Observation: The {agent.index}th collaborator agreed with your scores and reasoning. The agreement content is as follows: {agree_content}"
                            })
                        elif action.startswith("Query"):
                            maintain_flag = False
                            parts = action.split()
                            critiqued_agent_id = int(parts[1])
                            query_content = " ".join(parts[2:])
                            critiqued_agent = self.agents[critiqued_agent_id]
                            critiqued_agent.messages.append({
                                "role": "user",
                                "content": f"### Observation: The {agent.index}th collaborator requested clarification or further justification for your scores. Please carefully consider their query and decide whether to maintain or change your scores. The query content is as follows: {query_content}"
                            })
                        elif action.startswith("Disagree"):
                            maintain_flag = False
                            parts = action.split()
                            critiqued_agent_id = int(parts[1])
                            disagree_content = " ".join(parts[2:])
                            critiqued_agent = self.agents[critiqued_agent_id]
                            critiqued_agent.messages.append({
                                "role": "user",
                                "content": f"### Observation: The {agent.index}th collaborator disagreed with your scores and reasoning. Please carefully review their disagreement and consider whether to maintain or change your scores. The disagreement content is as follows: {disagree_content}"
                            })
                        elif action.startswith("Withdraw"):
                            continue

                        print(agent.scores)

                evaluation_scores = []
                for idx, agent in enumerate(self.agents):
                    evaluation_scores.append((
                        float(agent.scores['content_adequacy_score']),
                        float(agent.scores['conciseness_score']),
                        float(agent.scores['fluency_score']),
                    ))

                print(evaluation_scores)
                if len(set(evaluation_scores)) > 1:
                    same_flag = False

                if same_flag or maintain_flag:
                    break

                for idx, agent in enumerate(self.agents):
                    message = f"This is {turn}th round  of the negotiation process. Up to this round, my current scores and evaluation reason are as follows:\n"
                    message += f'Content Adequacy Score: {agent.scores["content_adequacy_score"]}\n'
                    message += f'Conciseness Score: {agent.scores["conciseness_score"]}\n'
                    message += f'Fluency Score: {agent.scores["fluency_score"]}\n'
                    message += f'Evaluation Reason: \n{agent.scores["evaluation_reason"]}\n'
                    message += f'Besides, I have performed the actions in this round: {agent.current_message}\n'
                    self_message = {"role": "assistant", "content": message}
                    agent.messages.append(self_message)

                for agent in self.agents:
                    response = f'###Observation: \nThis is {turn}th round  of the negotiation process.\n'
                    for other_agent in self.agents:
                        if other_agent.index != agent.index:
                            response += f'<Current evaluation of the {other_agent.index}th collaborator>\n'
                            response += f'Up to this round, the scores and evaluation reason of the {other_agent.index}th collaborator are as follows: \n'
                            response += f'Content Adequacy Score: {other_agent.scores["content_adequacy_score"]}\n'
                            response += f'Conciseness Score: {other_agent.scores["conciseness_score"]}\n'
                            response += f'Fluency Score: {other_agent.scores["fluency_score"]}\n'
                            response += f'Evaluation Reason: \n{other_agent.scores["evaluation_reason"]}\n'
                            response += f'</Current evaluation of the {other_agent.index}th collaborator>\n'
                            response += f'Besides, the {other_agent.index}th collaborator performed the actions: {other_agent.current_message}\n'
                    agent.messages.append({"role": "user", "content": response})

            (
                average_content_adequacy_score,
                average_conciseness_score,
                average_fluency_score,
                content_adequacy_scores,
                conciseness_scores,
                fluency_scores,
            ) = extract_final_code_summary_scores(self.agents)
            inter_content_adequacy_scores_list.append(content_adequacy_scores)
            inter_conciseness_scores_list.append(conciseness_scores)
            inter_fluency_scores_list.append(fluency_scores)
            return (
                average_content_adequacy_score,
                average_conciseness_score,
                average_fluency_score,
                content_adequacy_scores,
                conciseness_scores,
                fluency_scores,
                inter_content_adequacy_scores_list,
                inter_conciseness_scores_list,
                inter_fluency_scores_list,
            )

        def run_reason(average_content_adequacy_score, average_conciseness_score, average_fluency_score):
            messages = []
            system_message = {"role": "system", "content": CODE_SUMMARY_REASON_PROMPT}
            user_message1 = {
                "role": "user",
                "content": (
                    f"# Function\n{item['query']}\n\n"
                    f"# Comment\n{item['answer']}\n"
                ),
            }
            user_message2 = {
                "role": "user",
                "content": (
                    "After discussion and negotiation between collaborators, "
                    f"the average Content Adequacy score is {average_content_adequacy_score}, "
                    f"the average Conciseness score is {average_conciseness_score}, "
                    f"and the average Fluency score is {average_fluency_score}."
                ),
            }
            response = "Below are the evaluation reasons of different collaborators: \n"
            for agent in self.agents:
                response += f'<The {agent.index}th collaborator>\n'
                response += f'Content Adequacy Score: {agent.scores["content_adequacy_score"]}\n'
                response += f'Conciseness Score: {agent.scores["conciseness_score"]}\n'
                response += f'Fluency Score: {agent.scores["fluency_score"]}\n'
                response += f'{agent.scores["evaluation_reason"]}\n'
                response += f'</The {agent.index}th collaborator>\n'
            user_message3 = {"role": "user", "content": response}

            messages.extend([system_message, user_message1, user_message2, user_message3])
            evaluater_answer, usage = self.llm_client.chat(self.model, messages)
            report = evaluater_answer.strip()
            self.raw_outputs["reason_report"] = report
            return report

        initial_average_content_adequacy_score, initial_average_conciseness_score, initial_average_fluency_score = run_first()
        (
            average_content_adequacy_score,
            average_conciseness_score,
            average_fluency_score,
            final_content_adequacy_scores,
            final_conciseness_scores,
            final_fluency_scores,
            inter_content_adequacy_scores_list,
            inter_conciseness_scores_list,
            inter_fluency_scores_list,
        ) = run_discuss()
        overall_report = run_reason(
            average_content_adequacy_score,
            average_conciseness_score,
            average_fluency_score,
        )
        return (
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
        )
