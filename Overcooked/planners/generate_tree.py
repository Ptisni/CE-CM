from collections import deque, defaultdict
from planners.game import ParameterizedJointActionGame as pjag
import numpy as np
from typing import List, Tuple

def quantize(state: np.ndarray, decimals: int = 5) -> Tuple:
    """Round state to fixed decimals and convert to hashable tuple."""
    return tuple(np.round(state, decimals=decimals))

def generate_tree(env: pjag, max_depth: int, decimals: int = 5):
    """
    Generate a state-action tree with quantized float-vector states.

    Args:
        env (pjag): The environment instance.
        max_depth (int): Maximum depth of expansion.
        decimals (int): Decimal precision for quantization.

    Returns:
        dict: Tree of the form {state: {action: next_state}} with quantized keys.
    """
    initial_obs = env.reset()
    root_state = quantize(initial_obs)

    state_tree = defaultdict(dict)
    queue = deque()
    queue.append((root_state, env.get_copy(), 0))

    while queue:
        state_id, current_env, depth = queue.popleft()
        if depth >= max_depth:
            continue

        for action in env.legal_actions():
            env_copy = current_env.get_copy()
            obs, _, done, _ = env_copy.step(action)
            child_state_id = quantize(obs, decimals)
            state_tree[state_id][action] = child_state_id

            if not done:
                queue.append((child_state_id, env_copy, depth + 1))

    return state_tree

def is_trajectory_in_tree(tree: dict, trajectory: List[np.ndarray], depth: int = 2) -> bool:
    """
    Check if a given trajectory is valid within the state-action tree.

    Args:
        tree (dict): Tree in the form {state: {action: next_state}}.
        trajectory (List[np.ndarray]): List of state observations (float vectors).
        decimals (int): Decimal precision for quantization.

    Returns:
        bool: True if trajectory is present in the tree, False otherwise.
    """
    quantized_traj = [quantize(s) for s in trajectory[:depth]]

    for i in range(len(quantized_traj) - 1):
        current = quantized_traj[i]
        next_state = quantized_traj[i + 1]

        if current not in tree:
            return False

        if next_state not in tree[current].values():
            return False

    return True