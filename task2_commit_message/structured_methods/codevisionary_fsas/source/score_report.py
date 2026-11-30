# SPDX-License-Identifier: MIT
"""CodeVisionary FSAS adapted to commit-message What/Why scoring."""

from __future__ import annotations

import copy
import re
from typing import Any

from .prompts import (
    COMMIT_WHATWHY_NEGOTIATION_PROMPT,
    COMMIT_WHATWHY_REASON_PROMPT,
    COMMIT_WHATWHY_REPORT_PROMPT,
)


def extract_whatwhy_scores(answer):
    item = {}
    what_match = re.search(r'What Score:\s*(\d+(?:\.\d+)?)', answer)
    why_match = re.search(r'Why Score:\s*(\d+(?:\.\d+)?)', answer)
    item['what_score'] = float(what_match.group(1)) if what_match else None
    item['why_score'] = float(why_match.group(1)) if why_match else None

    if 'Evaluation Reason:' in answer:
        item['evaluation_reason'] = answer.split('Evaluation Reason:', 1)[1].strip()
    else:
        item['evaluation_reason'] = None
    return item


class CommitMessageLLMAgent:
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


def extract_final_whatwhy_scores(agents):
    what_scores = []
    why_scores = []
    what_sum = 0
    why_sum = 0
    what_num = 0
    why_num = 0

    print('*******************************')
    for idx, agent in enumerate(agents):
        what_score = agent.scores['what_score']
        why_score = agent.scores['why_score']
        what_scores.append(what_score)
        why_scores.append(why_score)
        if what_score != None:
            what_sum += what_score
            what_num += 1
        if why_score != None:
            why_sum += why_score
            why_num += 1

    average_what_score = what_sum/what_num
    average_why_score = why_sum/why_num
    return average_what_score, average_why_score, what_scores, why_scores


class CommitMessageScoreReporter:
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
        self.init_prompt = COMMIT_WHATWHY_REPORT_PROMPT
        self.llm_client = llm_client
        self.raw_outputs: dict[str, Any] = {
            "initial_reports": [],
            "discussion_reports": [],
            "reason_report": None,
        }
        self.agents = [
            CommitMessageLLMAgent(self.model, self.temperature, self.llm_client)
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
                    f"<Commit Message Evaluation Task>\n{item['query']}\n</Commit Message Evaluation Task>\n"
                    f"<Commit Message To Evaluate>\n{item['answer']}\n</Commit Message To Evaluate>\n"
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

                scores = extract_whatwhy_scores(response)
                agent.set_scores(scores)
                print(agent.scores)

                message = "I have evaluated the commit message and my initial What/Why scores and evaluation reason are as follows:\n"
                message += f'What Score: {agent.scores["what_score"]}\n'
                message += f'Why Score: {agent.scores["why_score"]}\n'
                message += f'Evaluation Reason: \n{agent.scores["evaluation_reason"]}\n'
                self_message = {"role": "assistant", "content": message}
                agent.messages.append(self_message)

                self_message = {
                    "role": "user",
                    "content": COMMIT_WHATWHY_NEGOTIATION_PROMPT + f"<Role Description>\n You are the {agent.index}th collaborator! \n</Role Description>",
                }
                agent.messages.append(self_message)

            for agent in self.agents:
                response = '###Observation: \n'
                for other_agent in self.agents:
                    if other_agent.index != agent.index:
                        response += f'<Current evaluation of the {other_agent.index}th collaborator>\n'
                        response += f'The initial What/Why scores and evaluation reason of the {other_agent.index}th collaborator are as follows:\n'
                        response += f'What Score: {other_agent.scores["what_score"]}\n'
                        response += f'Why Score: {other_agent.scores["why_score"]}\n'
                        response += f'Evaluation Reason: \n{other_agent.scores["evaluation_reason"]}\n'
                        response += f'</Current evaluation of the {other_agent.index}th collaborator>\n'
                agent.messages.append({"role": "user", "content": response})

            average_what_score, average_why_score, what_scores, why_scores = extract_final_whatwhy_scores(self.agents)
            return average_what_score, average_why_score

        def run_discuss():
            def extract_actions(message):
                actions = re.findall(r'### Action:\s*(.*?)\s*(?=###|$)', message, re.DOTALL)
                return actions if actions else None

            inter_what_scores_list = []
            inter_why_scores_list = []
            for turn in range(self.max_turn):
                print('***********RUN DISCUSS***********')
                print(f'**********************{turn}**********************')
                same_flag = True
                maintain_flag = True

                average_what_score, average_why_score, what_scores, why_scores = extract_final_whatwhy_scores(self.agents)
                inter_what_scores_list.append(what_scores)
                inter_why_scores_list.append(why_scores)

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
                            what_score = float(parts[1])
                            why_score = float(parts[2])
                            evaluation_reason = " ".join(parts[3:])
                            scores = {
                                'what_score': what_score,
                                'why_score': why_score,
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
                                "content": f"### Observation: The {agent.index}th collaborator agreed with your What/Why scores and reasoning. The agreement content is as follows: {agree_content}"
                            })
                        elif action.startswith("Query"):
                            maintain_flag = False
                            parts = action.split()
                            critiqued_agent_id = int(parts[1])
                            query_content = " ".join(parts[2:])
                            critiqued_agent = self.agents[critiqued_agent_id]
                            critiqued_agent.messages.append({
                                "role": "user",
                                "content": f"### Observation: The {agent.index}th collaborator requested clarification or further justification for your What/Why scores. Please carefully consider their query and decide whether to maintain or change your scores. The query content is as follows: {query_content}"
                            })
                        elif action.startswith("Disagree"):
                            maintain_flag = False
                            parts = action.split()
                            critiqued_agent_id = int(parts[1])
                            disagree_content = " ".join(parts[2:])
                            critiqued_agent = self.agents[critiqued_agent_id]
                            critiqued_agent.messages.append({
                                "role": "user",
                                "content": f"### Observation: The {agent.index}th collaborator disagreed with your What/Why scores and reasoning. Please carefully review their disagreement and consider whether to maintain or change your scores. The disagreement content is as follows: {disagree_content}"
                            })
                        elif action.startswith("Withdraw"):
                            continue

                        print(agent.scores)

                evaluation_scores = []
                for idx, agent in enumerate(self.agents):
                    evaluation_scores.append((float(agent.scores['what_score']), float(agent.scores['why_score'])))

                print(evaluation_scores)
                if len(set(evaluation_scores)) > 1:
                    same_flag = False

                if same_flag or maintain_flag:
                    break

                for idx, agent in enumerate(self.agents):
                    message = f"This is {turn}th round  of the negotiation process. Up to this round, my current What/Why scores and evaluation reason are as follows:\n"
                    message += f'What Score: {agent.scores["what_score"]}\n'
                    message += f'Why Score: {agent.scores["why_score"]}\n'
                    message += f'Evaluation Reason: \n{agent.scores["evaluation_reason"]}\n'
                    message += f'Besides, I have performed the actions in this round: {agent.current_message}\n'
                    self_message = {"role": "assistant", "content": message}
                    agent.messages.append(self_message)

                for agent in self.agents:
                    response = f'###Observation: \nThis is {turn}th round  of the negotiation process.\n'
                    for other_agent in self.agents:
                        if other_agent.index != agent.index:
                            response += f'<Current evaluation of the {other_agent.index}th collaborator>\n'
                            response += f'Up to this round, the What/Why scores and evaluation reason of the {other_agent.index}th collaborator are as follows: \n'
                            response += f'What Score: {other_agent.scores["what_score"]}\n'
                            response += f'Why Score: {other_agent.scores["why_score"]}\n'
                            response += f'Evaluation Reason: \n{other_agent.scores["evaluation_reason"]}\n'
                            response += f'</Current evaluation of the {other_agent.index}th collaborator>\n'
                            response += f'Besides, the {other_agent.index}th collaborator performed the actions: {other_agent.current_message}\n'
                    agent.messages.append({"role": "user", "content": response})

            average_what_score, average_why_score, what_scores, why_scores = extract_final_whatwhy_scores(self.agents)
            inter_what_scores_list.append(what_scores)
            inter_why_scores_list.append(why_scores)
            return average_what_score, average_why_score, what_scores, why_scores, inter_what_scores_list, inter_why_scores_list

        def run_reason(average_what_score, average_why_score):
            messages = []
            system_message = {"role": "system", "content": COMMIT_WHATWHY_REASON_PROMPT}
            user_message1 = {
                "role": "user",
                "content": (
                    f"<Commit Message Evaluation Task>\n{item['query']}\n</Commit Message Evaluation Task>\n"
                    f"<Commit Message To Evaluate>\n{item['answer']}\n</Commit Message To Evaluate>"
                ),
            }
            user_message2 = {
                "role": "user",
                "content": f"After discussion and negotiation between collaborators, the average What score is {average_what_score} and the average Why score is {average_why_score}",
            }
            response = "Below are the evaluation reasons of different collaborators: \n"
            for agent in self.agents:
                response += f'<The {agent.index}th collaborator>\n'
                response += f'What Score: {agent.scores["what_score"]}\n'
                response += f'Why Score: {agent.scores["why_score"]}\n'
                response += f'{agent.scores["evaluation_reason"]}\n'
                response += f'</The {agent.index}th collaborator>\n'
            user_message3 = {"role": "user", "content": response}

            messages.extend([system_message, user_message1, user_message2, user_message3])
            evaluater_answer, usage = self.llm_client.chat(self.model, messages)
            report = evaluater_answer.strip()
            self.raw_outputs["reason_report"] = report
            return report

        initial_average_what_score, initial_average_why_score = run_first()
        average_what_score, average_why_score, final_what_scores, final_why_scores, inter_what_scores_list, inter_why_scores_list = run_discuss()
        overall_report = run_reason(average_what_score, average_why_score)
        return (
            trajectory,
            average_what_score,
            average_why_score,
            final_what_scores,
            final_why_scores,
            overall_report,
            inter_what_scores_list,
            inter_why_scores_list,
        )
