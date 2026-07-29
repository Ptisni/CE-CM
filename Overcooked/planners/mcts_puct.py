import math
import numpy
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from precompute.q_table import QTable
from planners.game import JointActionGame
from tqdm import tqdm
from functools import lru_cache

PRECOMPUTE_PATH = os.path.join(os.getcwd(), "precompute", "exp_policies/")
# === Helper Classes ===

class MCTSAgentConfig:
    def __init__(self):
        self.discount = 0.99
        self.root_dirichlet_alpha = 0.25
        self.root_exploration_fraction = 0.3
        self.num_simulations = 200
        self.reuse_tree = False
        self.temperature = 0
        self.do_roll_outs = True
        self.number_of_roll_outs = 12
        self.max_roll_out_depth = 20
        self.precomputed = True
        self.debug = False
        self.rng = 42

class MinMaxStats:
    def __init__(self):
        self.maximum = -float("inf")
        self.minimum = float("inf")

    def update(self, value):
        self.maximum = max(self.maximum, value)
        self.minimum = min(self.minimum, value)

    def normalize(self, value):
        if self.maximum > self.minimum:
            return (value - self.minimum) / (self.maximum - self.minimum)
        return value


class Node:
    def __init__(self, prior=1):
        self.visit_count = 0
        self.prior = prior
        self.value_sum = 0
        self.children = {}
        self.observation = None
        self.reward = 0
        self.done = False
        self.game = None
        self.action = None # Action leading to this node, if applicable

    def expanded(self):
        return len(self.children) > 0

    def value(self):
        if self.visit_count == 0 or self.done:
            return 0
        return self.value_sum / self.visit_count

    def expand(self, observation, reward, done, game, initial_visit_count=0):
        self.done = done
        self.reward = reward
        self.observation = observation
        self.game = game
        self.visit_count = initial_visit_count
        for action in game.legal_actions():
            self.children[action] = Node()
            self.children[action].action = action  # Store the action leading to this child node

    def add_exploration_noise(self, dirichlet_alpha, exploration_fraction, rng):
        actions = list(self.children.keys())
        noise = rng.dirichlet([dirichlet_alpha] * len(actions))
        for a, n in zip(actions, noise):
            self.children[a].prior = self.children[a].prior * (1 - exploration_fraction) + n * exploration_fraction

# === Utilities ===

def select_action(node, temperature, rng):
    info = {}
    visit_counts = numpy.array(
        [child.visit_count for child in node.children.values()], dtype="int32"
    )
    # Paper-release preserves the historical action ordering used for the
    # submitted experiments. Revisit this in development before changing
    # planner semantics.
    actions = sorted(list(node.children.keys()))
    info["values"] = {action: value for action, value in zip(actions, visit_counts) if value > 0}
    if temperature == 0:
        return actions[numpy.argmax(visit_counts)], info
    elif temperature == float("inf"):
        return rng.choice(actions), info
    else:
        visit_count_distribution = visit_counts ** (1 / temperature)
        visit_count_distribution /= visit_count_distribution.sum()
        return rng.choice(actions, p=visit_count_distribution), info

    
class MCTS:
    def __init__(self, config: MCTSAgentConfig, game: JointActionGame):
        self.config = config
        self.node_cls = Node
        self.q_table = QTable.load_from_file(PRECOMPUTE_PATH + f"{game.name}.npy",)
        self.get_action_bias = lru_cache(maxsize=None)(self.get_action_bias)
        self.rng = numpy.random.default_rng(config.rng)

    def run(self, observation, reward, done, game, add_exploration_noise, override_root_with=None):
        pbar = tqdm(total=self.config.num_simulations, desc="MCTS Simulations") if self.config.debug else None
        root = override_root_with or self.node_cls(0)
        if override_root_with is None:
            root.expand(observation, reward, done, game.get_copy(), initial_visit_count=0)

        if add_exploration_noise:
            root.add_exploration_noise(
                dirichlet_alpha=self.config.root_dirichlet_alpha,
                exploration_fraction=self.config.root_exploration_fraction
            )

        min_max_stats = MinMaxStats()
        max_tree_depth = 0

        for _ in range(self.config.num_simulations):
            node = root
            search_path = [node]
            current_tree_depth = 0

            while node.expanded():
                current_tree_depth += 1
                action, node = self.select_child(node, min_max_stats)
                search_path.append(node)

            parent = search_path[-2]
            if not parent.done:
                game_copy = parent.game.get_copy()
                observation, reward, done, _ = game_copy.step(action)

                if self.config.do_roll_outs:
                    value = self.get_roll_out(game_copy,
                                         self.config.number_of_roll_outs,
                                         self.config.max_roll_out_depth,
                                         self.config.discount
                                        )
                    initial_visit_count = self.config.number_of_roll_outs - 1
                else:
                    value = reward
                    initial_visit_count = 0

                node.expand(observation, reward, done, game_copy, initial_visit_count)
            else:
                value = 0

            self.backpropagate(search_path, value, min_max_stats)
            max_tree_depth = max(max_tree_depth, current_tree_depth)
            pbar.update(1) if self.config.debug else None
        pbar.close() if self.config.debug else None

        return root, {"max_tree_depth": max_tree_depth}

    def select_child(self, node, min_max_stats):
        max_ucb = max(self.ucb_score(node, action, child, min_max_stats)
                      for action, child in node.children.items())
        best_actions = sorted([
            action for action, child in node.children.items()
            if self.ucb_score(node, action, child, min_max_stats) == max_ucb
        ],
        key=lambda x: (-x[1], x[0]))
        action_idx = self.rng.choice(len(best_actions))
        action = best_actions[action_idx]
        return action, node.children[action]

    def ucb_score(self, parent, action, child, min_max_stats):
        pb_c = math.sqrt(2) * math.sqrt(parent.visit_count) / (child.visit_count + 1)

        if self.config.precomputed:
            bias = self.get_action_bias(parent.game, action)
        else:
            bias = (1/len(parent.children))  # uniform prior

        prior_score = pb_c * bias
        value_score = min_max_stats.normalize(
            child.reward + self.config.discount * child.value()
        ) if child.visit_count > 0 else 0
        return prior_score + value_score

    def backpropagate(self, search_path, value, min_max_stats):
        for node in reversed(search_path):
            node.value_sum += value
            node.visit_count += 1
            min_max_stats.update(node.reward + self.config.discount * node.value())
            value = node.reward + self.config.discount * value

    def get_action_bias(self, game, action, temperature=3.):
        state = game.get_state()
        legal_actions = game.legal_actions()
        q_dict = self.q_table[state]
        # softmax the weights
        filtered_logits = [q_dict[a] for a in legal_actions]
        filtered_logits = numpy.array(filtered_logits, dtype=float)
        # scale by temperature
        scaled_logits = filtered_logits / (temperature + 1e-8)  # avoid division by zero
        weights = numpy.exp(scaled_logits - numpy.max(scaled_logits))   # for numerical stability
        weights /= weights.sum()   # normalize to sum to 1
        idx = legal_actions.index(action)
        if idx == -1:
            raise ValueError(f"Action {action} not found in legal actions: {legal_actions}")
        prob = weights[idx]
        return prob  # Convert index back to action tuple
    
    def get_roll_out(self, game, n, max_depth=None, discount=0.995):
        total_reward = 0
        # Paper-release preserves the historical rollout termination behavior
        # used for the submitted experiments. Revisit in development if changing
        # the Monte Carlo value estimator.
        done = False
        for _ in range(n):
            trajectory_reward = 0
            game_copy = game.get_copy()
            for it in range(max_depth):
                if done:
                    break    
                legal_actions = game_copy.legal_actions()
                action = legal_actions[self.rng.integers(0, len(legal_actions))]
                _, reward, done, info = game_copy.step(action)
                trajectory_reward += discount * reward
            total_reward += trajectory_reward / (it + 1)
        return total_reward
# === Agent Interface ===

class MCTSAgent:
    def __init__(self, config: MCTSAgentConfig, game: JointActionGame = None):
        self.game = game
        self.mcts = MCTS(config, self.game)
        self.result_node = None
        

    @property
    def config(self):
        return self.mcts.config

    def step(self, game_state: JointActionGame, observations, reward, done, output_debug_info=False):
        self.result_node, _ = self.mcts.run(
            observation=observations,
            reward=reward,
            game=game_state,
            add_exploration_noise=False,
            override_root_with=self.result_node if self.config.reuse_tree else None,
            done=done
        )
        action, info = select_action(self.result_node, temperature=self.config.temperature, rng=self.mcts.rng)
        return (action, info) if output_debug_info else (action, None)
    
    def get_tree(self, game_state: JointActionGame, observations, reward, done):
        return self.mcts.run(
            observation=observations,
            reward=reward,
            game=game_state,
            add_exploration_noise=False,
            override_root_with=self.result_node if self.config.reuse_tree else None,
            done=done
        )
    
    def get_action_probability(self, state, action):
        if not self.result_node or not self.result_node.expanded():
            raise ValueError("MCTS tree is not built yet. Call step() first.")
        legal_actions = self.game.legal_actions()
        if action not in legal_actions:
            return 0.0
        visit_counts = numpy.array(
            [self.result_node.children[a].visit_count for a in legal_actions], dtype="int32"
        )
        total_visits = visit_counts.sum()
        if total_visits == 0:
            return 0.0
        return visit_counts[legal_actions.index(action)] / total_visits
