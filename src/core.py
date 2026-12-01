import os
import json
import re
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any
import src.atomic_thinking_library as atomic_thinking_library

from src.dag_generate import parse_response_to_dag, build_level_grouped_json, get_execution_order
from src.config import get_settings
from src.prompts import build_reasoning_plan_prompt, build_final_answer_prompt
from src.output_utils import emit_event, print_dag_structure

logger = logging.getLogger("Structured_Test_Time_Reasoning_Framework")

# Action name mapping (code name → paper name)
ACTION_DISPLAY_NAMES = {
    "extract_core_facts": "Extract_Core_Facts",
    "list_assumptions": "List_Assumptions", 
    "break_into_steps": "Deconstruct_Problem",
    "timeline_causal_chain": "Trace_Causal_Chain",
    "infer_typical_behavior": "Predict_Social_Behavior",
    "draw_causal_graph": "Map_Causual_Graph",
    "generate_counterfactuals": "Simulate_Counterfactuals",
    "top_down_reasoning": "Deductive_Synthesis",
    "bottom_up_reasoning": "Inductive_Abstraction",
}

settings = get_settings()

def _env_bool(key: str, default: bool = False) -> bool:
    v = os.environ.get(key)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


def init_llm(llm, call_fn=None):
    """Initialize LLM handler for core by delegating to atomic_thinking_library.set_llm."""
    atomic_thinking_library.set_llm(llm, call_fn=call_fn)


def create_call_slm(llm):
    def _call(prompt, max_new_tokens=3000, temperature=0.1, top_p=0.9, problem_id=None, **kwargs):
        output = llm(
            prompt,
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        return output["choices"][0]["text"].strip()
    return _call


def _emit_event(event_type: str, payload: dict) -> None:
    emit_event(event_type, payload, settings=settings, logger=logger)


def _log_execution_plan(G, grouped_json: List[Dict[str, Any]]) -> None:
    print_dag_structure(
        G,
        grouped_json,
        action_display_names=ACTION_DISPLAY_NAMES,
        settings=settings,
        logger=logger,
    )


def choose_reasoning_tool_prompt(problem: str) -> str:
    return build_reasoning_plan_prompt(problem)


def summarize_final_answer(user_input: str, final_dag: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    reasoning_trace = ""
    for step in final_dag:
        for action in step["actions"]:
            reasoning_trace += f"{action['action']}: {action['result']}\n"

    final_prompt = build_final_answer_prompt(user_input, reasoning_trace)
    final_response = atomic_thinking_library.call_slm(final_prompt)

    final_step = {
        "step": len(final_dag),
        "actions": [
            {
                "action": "final_answer",
                "inputs": [
                    {"source": act["action"], "type": "result"}
                    for step in final_dag
                    for act in step["actions"]
                ],
                "result": final_response,
            }
        ],
    }
    final_dag.append(final_step)
    return final_dag


ACTION_MAP = {
    "extract_core_facts": atomic_thinking_library.extract_core_facts,
    "list_assumptions": atomic_thinking_library.list_assumptions,
    "break_into_steps": atomic_thinking_library.break_into_steps,
    "timeline_causal_chain": atomic_thinking_library.timeline_causal_chain,
    "infer_typical_behavior": atomic_thinking_library.infer_typical_behavior,
    "draw_causal_graph": atomic_thinking_library.draw_causal_graph,
    "generate_counterfactuals": atomic_thinking_library.generate_counterfactuals,
    "top_down_reasoning": atomic_thinking_library.top_down_reasoning,
    "bottom_up_reasoning": atomic_thinking_library.bottom_up_reasoning,
    "think_of_opposing_view": atomic_thinking_library.think_of_opposing_view,
    
}


def extract_final_answer(raw_result: str) -> str:
    if not isinstance(raw_result, str):
        return ""
    cleaned = re.sub(r"```(?:json)?", "", raw_result).strip("` \n")
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and "final_answer" in parsed:
            return parsed["final_answer"].strip().lower()
    except Exception:
        pass
    match = re.search(r'final[_\s]?answer\s*[:=]\s*["\']?([a-zA-Z]+)["\']?', cleaned, re.IGNORECASE)
    if match:
        return match.group(1).strip().lower()
    return cleaned.strip().lower()


def run_dag(problem: str, dag: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    executed_dag = dag.copy()
    past_results = {}

    for step in executed_dag:
        for action in step["actions"]:
            name = action["action"]
            func = ACTION_MAP.get(name)

            if func is None:
                if settings.show_logs:
                    logger.warning("Unknown action: %s, skipping", name)
                continue

            local_trace = ""
            for inp in action.get("inputs", []):
                src = inp.get("source")
                if src in past_results:
                    local_trace += f"{src}: {past_results[src]}\n"
                else:
                    if isinstance(src, str) and "#" in src:
                        base_src = src.split("#", 1)[0]
                        if base_src in past_results:
                            local_trace += f"{base_src}: {past_results[base_src]}\n"

            # Display name mapping
            display_name = ACTION_DISPLAY_NAMES.get(name, name)
            
            if settings.show_logs:
                logger.info("------------------------------------------------------------")
                logger.info("Step %s - Action: %s", step['step'], name)
            
            # step_start is OFF by default as it's too noisy for human-readable logs
            # Enable with EMIT_STEP_START=1 if needed
            if _env_bool("EMIT_STEP_START", default=False):
                _emit_event("step_start", {"step": step['step'], "action": name})

            result = func(problem, local_trace.strip())

            action["result"] = result
            past_results[name] = result
            
            if settings.show_logs:
                logger.info("Result: %s", str(result))
            _emit_event("step_result", {"step": step['step'], "action": display_name, "result": str(result)})

    return executed_dag


def _clean_json_text(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def parse_final_json(result_field):
    if result_field is None:
        return None
    if isinstance(result_field, dict):
        return result_field
    if not isinstance(result_field, str):
        return None
    txt = _clean_json_text(result_field)
    try:
        return json.loads(txt)
    except Exception:
        pass
    m = re.search(r"\{.*\}", result_field, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


def _serialize_graph(G) -> dict:
    try:
        nodes = []
        for n in G.nodes:
            attrs = dict(G.nodes[n]) if hasattr(G, "nodes") else {}
            node_obj = {"id": n}
            node_obj.update(attrs)
            nodes.append(node_obj)
        edges = [[u, v] for u, v in G.edges]
        return {"nodes": nodes, "edges": edges}
    except Exception as e:
        logger.warning("Failed to serialize graph: %s", e)
        return {"nodes": [], "edges": []}


_DEFAULT_JSONL_PATH = str((Path(__file__).resolve().parent.parent / "reasoning_trace.jsonl"))
JSONL_LOG_PATH = os.environ.get("JSONL_PATH", _DEFAULT_JSONL_PATH)


def _append_jsonl_log(
    user_input: str,
    final_answer: str,
    final_reason: Optional[str],
    initial_dag: Dict[str, Any],
    final_dag: List[Dict[str, Any]],
) -> None:
    try:
        os.makedirs(os.path.dirname(JSONL_LOG_PATH), exist_ok=True)
        record = {
            "input": user_input,
            "final_answer": final_answer,
            "reason": final_reason,
            "initial_dag": initial_dag,
            "final_dag": final_dag,
        }
        with open(JSONL_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if settings.show_logs:
            logger.info("Saved JSONL log to %s", JSONL_LOG_PATH)
    except Exception as e:
        if settings.show_logs:
            logger.warning("Failed to write JSONL log: %s", e)


def solve(user_input: str) -> dict:
    if settings.show_logs:
        logger.info("=== Problem ===")
        logger.info("%s", user_input)
    _emit_event("problem", {"input": user_input})

    prompt = choose_reasoning_tool_prompt(user_input)
    response = atomic_thinking_library.call_slm(prompt)

    G = parse_response_to_dag(response)
    grouped_json = build_level_grouped_json(G)
    initial_dag_serialized = _serialize_graph(G)

    # Execute DAG
    final_dag = run_dag(user_input, grouped_json)
    
    # Display DAG structure after all steps are executed
    _log_execution_plan(G, grouped_json)
    
    final_dag = summarize_final_answer(user_input, final_dag)

    last_action = final_dag[-1]["actions"][0]
    raw_final = last_action.get("result", None)
    parsed_json = parse_final_json(raw_final)

    if isinstance(parsed_json, dict):
        final_answer = parsed_json.get("final_answer", None)
        final_reason = parsed_json.get("reason", None)
        final_json_str = json.dumps(parsed_json, ensure_ascii=False)
    else:
        final_answer = extract_final_answer(raw_final)
        final_reason = None
        final_json_str = None

    _emit_event("final", {"final_answer": final_answer, "reason": final_reason})

    _append_jsonl_log(
        user_input=user_input,
        final_answer=final_answer if isinstance(final_answer, str) else str(final_answer),
        final_reason=final_reason if isinstance(final_reason, str) else (str(final_reason) if final_reason is not None else None),
        initial_dag=initial_dag_serialized,
        final_dag=final_dag,
    )

    return {
        "problem": user_input,
        "initial_dag": initial_dag_serialized,
        "final_dag": final_dag,
        "final_answer": final_answer,
        "final_reason": final_reason,
        "final_json": final_json_str,
        "final_raw": raw_final
    }


