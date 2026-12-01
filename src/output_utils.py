"""
Output / visualization helpers.

This module contains user-facing printing logic so core.py can focus on
planning/execution and logging.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List


def emit_event(event_type: str, payload: dict, *, settings, logger) -> None:
    """
    Print structured events and human-readable output.
    - When settings.show_logs is True, prints JSON lines (for debugging/trace).
    - Always prints the formatted user-facing blocks.
    """
    try:
        if settings.show_logs:
            line = json.dumps({"type": event_type, "payload": payload}, ensure_ascii=False)
            print(line, flush=True)

        if event_type == "problem":
            print(f"\n{'='*80}", flush=True)
            print("Question", flush=True)
            print(f"{'='*80}", flush=True)
            print(f"{payload.get('input', '')}", flush=True)
            print(f"{'='*80}\n", flush=True)

        elif event_type == "step_result":
            action_name = payload.get("action", "")
            step = payload.get("step", "")
            result_text = str(payload.get("result", ""))
            print(f"\nStep {step} | {action_name}", flush=True)
            print(f"{'-'*80}", flush=True)
            print(result_text, flush=True)
            print(f"{'-'*80}\n", flush=True)

        elif event_type == "final":
            # final is handled by the CLI wrapper (run.py) for concise printing
            pass

    except Exception as e:
        if getattr(settings, "show_logs", False):
            logger.warning("Failed to emit event: %s", e)


def print_dag_structure(G, grouped_json: List[Dict[str, Any]], *, action_display_names: Dict[str, str], settings, logger) -> None:
    """
    Visualize and display DAG execution plan in a readable format.
    """
    print("\n" + "=" * 80)
    print("Reasoning DAG Structure")
    print("=" * 80)

    # Print nodes and reasons
    print("\nActions:")
    for step in grouped_json:
        actions = step.get("actions", []) or []
        for action in actions:
            action_name = action.get("action", "")
            node_id = action.get("node", "")
            display_name = action_display_names.get(action_name, action_name)
            reason = action.get("reason", "")
            print(f"  • [{node_id}] {display_name}")
            if reason:
                print(f"        └─ reason : {reason}")

    # Print dependencies (edges)
    print("\nDependencies:")
    if hasattr(G, "edges") and len(list(G.edges)) > 0:
        for u, v in G.edges:
            u_base = G.nodes[u].get("base_name", u.split("#")[0])
            v_base = G.nodes[v].get("base_name", v.split("#")[0])
            u_display = action_display_names.get(u_base, u)
            v_display = action_display_names.get(v_base, v)
            print(f"  {u_display} → {v_display}")
    else:
        print("  (No dependencies - parallel execution)")

    # Print execution order (by step)
    print("\n⚡ Execution Order:")
    for step in grouped_json:
        step_no = step.get("step", "?")
        actions = step.get("actions", []) or []
        action_names = [action_display_names.get(a.get("action", ""), a.get("action", "")) for a in actions]
        if len(action_names) > 1:
            print(f"  Step {step_no}: {' & '.join(action_names)} (parallel)")
        elif action_names:
            print(f"  Step {step_no}: {action_names[0]}")

    print("=" * 80 + "\n")

    # Detailed logs for debugging (only when show_logs is True)
    if getattr(settings, "show_logs", False):
        logger.info("=== DAG Execution Plan (By Steps) ===")
        for step in grouped_json:
            step_no = step.get("step", "?")
            actions = step.get("actions", []) or []
            items = []
            for a in actions:
                act = a.get("action", "")
                node = a.get("node", "")
                items.append(f"{act} [{node}]")
            logger.info("Step %s (%d actions): %s", step_no, len(actions), ", ".join(items))


