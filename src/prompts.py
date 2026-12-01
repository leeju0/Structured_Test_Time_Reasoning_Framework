"""
Prompt templates used by the framework.

This module is intentionally "pure": it only builds prompt strings and does not
call the model. This keeps prompts reusable and makes core.py smaller.
"""

from __future__ import annotations


def build_reasoning_plan_prompt(problem: str) -> str:
    return f"""
You are given the following problem:

{problem}

You have access to reasoning **Actions ONLY from the following Action list**.

### Action list :
Prior Knowledge Reasoning
- extract_core_facts – Identify only the essential facts and conditions of the problem.
- list_assumptions – Explicitly list all assumptions you're making.
- break_into_steps – Solve the problem by breaking it into concrete, executable steps and carrying out each step in order.
- timeline_causal_chain – Lay out events in time order with cause-effect links.
- infer_typical_behavior – Predict what a typical person would do in this situation.
- draw_causal_graph – Visualize causal links among key elements in a diagram.
- generate_counterfactuals – Imagine how outcomes change if conditions were different.
- top_down_reasoning – Start from the big picture and reason down to the details.
- bottom_up_reasoning – Use small details to infer the overall structure or meaning.

---
### RULES:
1. Only use actions from the list.
2. Select the actions that are most relevant for solving the problem.
3. Organize them as a **directed acyclic graph (DAG)** representing the reasoning flow.
   - Each node must be a dictionary with at least "name" and "reason" field.
   - "reason" must be 1 sentence explaining why this action is necessary.
4. The structure does not need to be linear. Use branching or merging paths when appropriate.
5. Do NOT output any explanation or commentary. Only return pure, valid JSON.
6. Before finalizing, re-check that all rules are followed.

---

### Output Format:

```json
{{
  "nodes": [
    {{"name": "...", "reason": "..."}} ,
    {{"name": "...", "reason": "..."}} ,
    {{"name": "...", "reason": "..."}}
  ],
  "edges": [
    ["...", "..."],
    ["...", "..."]
  ]
}}
```

Output :
"""


def build_final_answer_prompt(user_input: str, reasoning_trace: str) -> str:
    return f"""
Original Problem:
{user_input}

Reasoning trace so far:
{reasoning_trace}

Your task:
- Based on the reasoning trace above, provide the FINAL ANSWER to the problem.
- Respond ONLY in valid JSON with the following format:

```json
{{
  "final_answer": "",
  "reason": "One or two sentences summarizing the key reason"
}}
```
"""


