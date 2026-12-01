from typing import Optional
import logging

logger = logging.getLogger("Structured_Test_Time_Reasoning_Framework")

CURRENT_PROBLEM_ID = None
_default_llm = None
GLOBAL_CALL_SLM = None  # Store call_slm function passed from main

def set_llm(llm, call_fn: Optional[callable] = None):
    """Function to connect LLM handler and call_slm"""
    global _default_llm, GLOBAL_CALL_SLM
    _default_llm = llm
    if call_fn is not None:
        GLOBAL_CALL_SLM = call_fn  # Connect version with statistics from main


def _require_llm(llm):
    handler = llm or _default_llm
    if handler is None:
        raise ValueError("LLM handler is not set. Please call set_llm(llm) first.")
    return handler


def call_slm(prompt, max_new_tokens=3000, temperature=0.1, llm=None, problem_id=None) -> str:
    """Reuse main's call_slm to reflect statistics"""
    global CURRENT_PROBLEM_ID 

    if problem_id is not None:
        CURRENT_PROBLEM_ID = problem_id

    if GLOBAL_CALL_SLM is not None:
        return GLOBAL_CALL_SLM(prompt, problem_id=CURRENT_PROBLEM_ID)
    else:
        llm = _require_llm(llm)
        output = llm(
            prompt,
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.9,
        )
        return output["choices"][0]["text"].strip()

# Common prompt builder: always insert problem/trace with labels
def _mk_prompt(problem: str, reasoning_trace: str, instruction: str) -> str:
    return f"""### Problem
{problem}

### Reference Context (Previous Steps)
{reasoning_trace}

### Task
{instruction}

### Guidelines
1. **Use Provided Data**: Base your reasoning strictly on the information found in the 'Reference Context'.

Response :
"""

# ====== Reasoning functions (all with same signature) ======
def chitchat_response(problem: str, reasoning_trace: str = "") -> str:
    instruction = (
      "Respond naturally when the input is a greeting, casual comment, or non-task-oriented message."
    )
    return call_slm(_mk_prompt(problem, reasoning_trace, instruction))

def extract_core_facts(problem: str, reasoning_trace: str = "") -> str:
    instruction = (
      "Extract and summarize only the core facts and essential information needed to solve this problem. "
      "Eliminate irrelevant details. Focus on conditions, constraints, key variables, and goals."
    )
    return call_slm(_mk_prompt(problem, reasoning_trace, instruction))

def list_assumptions(problem: str, reasoning_trace: str = "") -> str:
    instruction = (
        "List all explicit and implicit assumptions you're making to approach this problem. "
        "Include hidden premises, logical defaults, and anything taken for granted."
    )
    return call_slm(_mk_prompt(problem, reasoning_trace, instruction))
def break_into_steps(problem: str, reasoning_trace: str = "") -> str:
    instruction = (
        "Break it down into a step-by-step sequence of actions or sub-problems. "
        "Clearly explain what needs to be done at each step to move toward the solution."
    )
    return call_slm(_mk_prompt(problem, reasoning_trace, instruction))

def timeline_causal_chain(problem: str, reasoning_trace: str = "") -> str:
    instruction = (
        "Organize the events, actions, or changes in chronological order. "
        "For each step, explain the cause and effect relationship — what caused it and what resulted."
    )
    return call_slm(_mk_prompt(problem, reasoning_trace, instruction))

def infer_typical_behavior(problem: str, reasoning_trace: str = "") -> str:
    instruction = (
        "Based on common human behavior or general patterns, infer what a typical person or agent would do in this scenario. "
        "Note how the expected behavior matches or conflicts with what is observed."
    )
    return call_slm(_mk_prompt(problem, reasoning_trace, instruction))

def draw_causal_graph(problem: str, reasoning_trace: str = "") -> str:
    instruction = (
        "Identify the key elements (nodes) and draw a causal graph showing how they influence each other. "
        "Use directed edges to indicate cause-effect relationships. Provide a textual description of the graph."
    )
    return call_slm(_mk_prompt(problem, reasoning_trace, instruction))

def generate_counterfactuals(problem: str, reasoning_trace: str = "") -> str:
    instruction = (
        "Imagine one key element was different. "
        "What would have happened if that element had been changed, removed, or reversed? "
        "Provide one or more counterfactual scenarios and reason through their consequences."
    )
    return call_slm(_mk_prompt(problem, reasoning_trace, instruction))

def top_down_reasoning(problem: str, reasoning_trace: str = "") -> str:
    instruction = (
        "Start by identifying the big picture structure or overall pattern. "
        "Then, zoom in to analyze the details within that framework. "
        "Use a top-down reasoning approach."
    )
    return call_slm(_mk_prompt(problem, reasoning_trace, instruction))

def bottom_up_reasoning(problem: str, reasoning_trace: str = "") -> str:
    instruction = (
        "Begin from these specific details or clues, and try to infer the larger structure, pattern, or conclusion that they support. "
        "Use a bottom-up reasoning strategy."
    )
    return call_slm(_mk_prompt(problem, reasoning_trace, instruction))

def think_of_opposing_view(problem: str, reasoning_trace: str = "") -> str:
    instruction = (
        "Now, imagine someone strongly disagrees with your conclusion. "
        "What are the most plausible counterarguments, exceptions, or flaws in your reasoning? "
        "List them as if you are your own most critical opponent."
    )
    return call_slm(_mk_prompt(problem, reasoning_trace, instruction))


