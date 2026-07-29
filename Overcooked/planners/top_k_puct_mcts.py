import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from precompute.q_table import QTable
from planners.game import JointActionGame
import heapq
from planners.mcts_puct import MCTSAgent, MCTSAgentConfig, select_action, Node

def mcts(game: JointActionGame):
    mcts_config = MCTSAgentConfig()
    mcts_agent = MCTSAgent(mcts_config, game)
    root_node, info = mcts_agent.get_tree(game, game.get_state(), 0, False)
    depth = info['max_tree_depth']
    # traverse the tree to create a plan
    plan = []
    current_node = root_node
    while current_node and current_node.expanded():
        action, _ = select_action(current_node, temperature=0, rng=mcts_agent.mcts.rng)
        current_node = current_node.children.get(action)
        plan.append(action)
    
    return root_node, depth, plan

def state_set_distance(x: list, y: list) -> float:
    """
    Calculate the state set distance between two plans.
    
    Returns a float in the range [0, 1] indicating the distance between the specified plans in 
    terms of the states appearing in either plan. The distance is calculated as the fraction of 
    unique states in x that do not appear in y. A distance of 1.0 indicates that no states from x 
    are shared with y, while a distance of 0.0 indicates that all states from x appear in y.
    """
    x = set(tuple(node.observation) for node in x if node.expanded())
    y = set(tuple(node.observation) for node in y if node.expanded())
    return len(x - y) / len(x) if not len(x) == 0 else 0.0

def plan_diversity(plan, plan_set, distance_metric=state_set_distance):
    """
    Calculate the diversity of the specified plan relative to a set of plans.

    Returns a float in the range [0, 1] indicating the distance from the plan to the closest plan 
    in the set, where 1.0 is maximally diverse and 0.0 is minimally diverse.
    """
    return min(distance_metric(plan, x) for x in plan_set) if plan_set else 1.0

def extract_plans(root_node, k=None, diversity=0.35, as_nodes=False, max_depth=None, min_length=5):
    """
    Extract top-k diverse, long plans from an MCTS tree.

    Args:
        root_node (MCTSNode): Root of the MCTS tree.
        k (int): Max number of plans to return, or None for unlimited.
        diversity (float): Minimum diversity between plans, in [0, 1].
        as_nodes (bool): If True, return plans as node sequences; else action sequences.
        max_depth (int): Maximum depth to search.
        min_length (int): Minimum number of actions a plan must contain.

    Returns:
        List of plans (each a list of actions or nodes).
    """
    assert max_depth is not None, "max_depth must be specified to limit search"
    
    leaf_plans = []
    open_list = [[root_node]]

    while open_list:
        plan = open_list.pop()
        node = plan[-1]
        plan_length = len(plan) - 1

        if plan_length >= max_depth or not node.children:
            if plan_length >= min_length:
                leaf_plans.append(plan)
            continue

        for child in node.children.values():
            open_list.append(plan + [child])

    # Sort leaf plans by descending length
    leaf_plans.sort(key=lambda p: len(p), reverse=True)

    # Select diverse top-k plans
    top_plans = []
    for plan in leaf_plans:
        if k is not None and len(top_plans) >= k:
            break
        pd = plan_diversity(plan, top_plans)
        if pd >= diversity:
            top_plans.append(plan)

    if as_nodes:
        return top_plans
    else:
        return [
            [node.action for node in plan[1:]]  # skip root
            for plan in top_plans
        ]


class PriorityQueue:
    """
    A queue that provides access to items in priority order.
    
    The queue is implemented using a heap structure, where the item at the top of the heap has the 
    highest priority. Item ordering is stable: when multiple items have the same priority, 
    insertion order is used to break ties.
    """

    def __init__(self):
        self._items = []
        self._entry_count = 0

    def push(self, item, priority):
        heapq.heappush(self._items, (-priority, self._entry_count, item))
        self._entry_count += 1
    
    def pop(self, with_priority=False):
        """Return the highest-priority item or (item, priority) if `with_priority` is True."""
        priority, _, item = heapq.heappop(self._items)
        return (item, -priority) if with_priority else item
    
    def __len__(self):
        return len(self._items)
    


def visualize_tree(root, max_depth=3, node_limit=1000, name='MCTS Tree'):
    """
    Visualizes the MCTS tree using graphviz.

    Args:
        root (Node): The root node of the MCTS tree.
        max_depth (int): Maximum depth to visualize.
        node_limit (int): Maximum number of nodes to render.
        name (str): Name of the tree.
    """
    from graphviz import Digraph

    dot = Digraph(name)
    node_id_counter = [0]
    visited = set()

    def add_node(node, parent_id=None, action=None, depth=0):
        if node in visited or len(visited) >= node_limit or depth > max_depth or node.visit_count == 0: # only render nodes with visits
            return

        visited.add(node)
        node_id = f"n{node_id_counter[0]}"
        node_id_counter[0] += 1

        label = (
            f"Visits: {node.visit_count}\n"
            f"Value: {node.value():.2f}\n"
            f"Reward: {node.reward}\n"
            f"Done: {node.done}"
        )

        dot.node(node_id, label, shape="box", style="filled", fillcolor="lightblue")

        if parent_id is not None:
            dot.edge(parent_id, node_id, label=str(action))

        for action, child in node.children.items():
            add_node(child, node_id, action, depth + 1)

    add_node(root)

    return dot