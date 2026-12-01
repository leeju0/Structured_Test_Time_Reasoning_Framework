# DAG related
import json
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict
import logging

logger = logging.getLogger("Structured_Test_Time_Reasoning_Framework")
def parse_response_to_dag(response: str):
    if "Output :" in response:
        response = response.split("Output :")[1].strip()

    if "```json" in response:
        response = response.split("```json")[1].split("```")[0].strip()
    elif "```" in response:
        response = response.split("```")[1].split("```")[0].strip()

    data = json.loads(response)

    G = nx.DiGraph()
    
    # Assign index to distinguish nodes with the same name
    name_counts = {}
    node_map = defaultdict(list)  # base_name -> [unique_name1, unique_name2,...]

    for idx, node in enumerate(data["nodes"]):
        base_name = node["name"]
        reason = node.get("reason", "")
        count = name_counts.get(base_name, 0) + 1
        name_counts[base_name] = count
        unique_name = f"{base_name}#{count}"

        # Add node
        G.add_node(unique_name, reason=reason, base_name=base_name)
        node_map[base_name].append(unique_name)

    # Consume node instances with same base_name in 'appearance order'
    # Manage both src/tgt with one counter to minimize self-loop/circular mapping
    name_use_counter = defaultdict(int)

    for src, tgt in data["edges"]:
        if src not in node_map or tgt not in node_map:
            continue

        src_idx = min(name_use_counter[src], len(node_map[src]) - 1)
        tgt_idx = min(name_use_counter[tgt] + (1 if src == tgt else 0), len(node_map[tgt]) - 1)

        src_node = node_map[src][src_idx]
        tgt_node = node_map[tgt][tgt_idx]

        # Consume instance (progress step)
        name_use_counter[src] += 1

        if src_node != tgt_node and not G.has_edge(src_node, tgt_node):
            G.add_edge(src_node, tgt_node)


    return G


def get_node_levels(G):
    """Calculate level for each node (based on topological order)"""
    levels = {}
    for node in nx.topological_sort(G):
        preds = list(G.predecessors(node))
        levels[node] = max([levels[p] for p in preds], default=-1) + 1
    return levels


def get_level_positions(levels, vertical_spacing=1.5):
    """Set node positions based on level (x=level, y=alignment position within level)"""
    from collections import defaultdict

    level_to_nodes = defaultdict(list)
    for node, level in levels.items():
        level_to_nodes[level].append(node)

    pos = {}
    for level, nodes in level_to_nodes.items():
        num_nodes = len(nodes)
        y_start = -(num_nodes - 1) * vertical_spacing / 2  # Center align
        for i, node in enumerate(nodes):
            pos[node] = (level, y_start + i * vertical_spacing)
    return pos

def visualize_pipeline_dag(G, title="Reasoning Tool DAG"):
    levels = get_node_levels(G)
    pos = get_level_positions(levels)
    node_labels = {node: node for node in G.nodes}

    plt.figure(figsize=(12, 6))  # Slightly wider

    nx.draw(
        G, pos,
        with_labels=True,
        labels=node_labels,
        node_color="lightblue",
        edge_color="gray",
        node_size=3500,
        font_size=10,
        font_weight='bold',
        arrows=True,
        arrowstyle="->",
        arrowsize=25,     
        width=2.0,       
        connectionstyle='arc3,rad=0.05'
    )

    plt.title(title, fontsize=18)
    plt.margins(0.2)  
    plt.tight_layout()
    plt.show()


def get_execution_order(G):
    """
    Return execution order of DAG via topological sort
    """
    try:
        return list(nx.topological_sort(G))
    except nx.NetworkXUnfeasible:
        raise ValueError("Graph contains a cycle, cannot determine execution order.")

def get_dependency_map(G):
    """
    For each node: which nodes' outputs are used as inputs (predecessor nodes)
    """
    dependency_map = {}
    for node in G.nodes:
        preds = list(G.predecessors(node))
        dependency_map[node] = preds
    return dependency_map

def build_level_grouped_json(G):
    levels = get_node_levels(G)  # {'node_name': level, ...}
    dep_map = get_dependency_map(G)

    # level → list of actions
    step_map = {}
    for node, level in levels.items():
        if level not in step_map:
            step_map[level] = []

        # inputs → explicitly change to source/result structure
        inputs = [{"source": pred, "type": "result"} for pred in dep_map[node]]

        step_map[level].append({
            "node": node,  # Unique node ID (e.g., name#1)
            "action": G.nodes[node].get("base_name", node),  # base_name for execution
            "reason": G.nodes[node].get("reason", ""),
            "inputs": inputs,
            "result": None
        })

    # Sort by level and assign step numbers
    structured = []
    for step, level in enumerate(sorted(step_map.keys())):
        structured.append({
            "step": step,
            "actions": step_map[level]
        })

    return structured

