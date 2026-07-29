from collections import defaultdict
from copy import deepcopy

import gymnasium as gym
import numpy as np
import pytest

from planners.baseline import BaselineAgent
from planners.game import JointActionGame, ParameterizedJointActionGame
from planners.generate_tree import generate_tree, is_trajectory_in_tree, quantize
from planners.mcts_puct import MCTS, MCTSAgent, MCTSAgentConfig, MinMaxStats, Node, select_action
from planners.top_k_puct_mcts import PriorityQueue, extract_plans, plan_diversity, state_set_distance
from precompute.q_table import QTable


class FakeMacroEnv:
    def __init__(self):
        self.action_space = gym.spaces.Discrete(15)
        self.nametag = "fake-level"
        self.closed = False
        self.step_count = 0
        self.unwrapped = self

    def __deepcopy__(self, memo):
        copied = type(self)()
        copied.step_count = self.step_count
        return copied

    def reset(self):
        self.step_count = 0
        return [np.array([0.0, 0.0])], {}

    def run(self, joint_action):
        self.step_count += 1
        obs = np.array([float(joint_action[0]), float(joint_action[1])])
        return [obs], [float(sum(joint_action))], self.step_count >= 2, {"macro": joint_action}

    def step(self, action):
        self.step_count += 1
        return [np.array([1.0, 2.0])], [3.0], False, False, {"micro": action}

    def get_avail_macro_actions(self):
        return ([0, 1, 2], [0, 1, 2])

    def get_macro_vector_obs(self):
        return [np.array([9.0, 8.0])]

    def close(self):
        self.closed = True


def test_joint_action_game_wraps_env_and_filters_legal_actions():
    game = JointActionGame(FakeMacroEnv())

    assert game.name == "fake-level"
    assert game.reset().tolist() == [0.0, 0.0]
    assert (0, 0) not in game.legal_actions()
    assert all(action[0] != action[1] for action in game.legal_actions())
    obs, reward, done, info = game.step((1, 2))
    assert obs.tolist() == [1.0, 2.0]
    assert reward == 3.0
    assert done is False
    assert info == {"macro": [1, 2]}

    obs, reward, done, info = game.micro_step([4, 4])
    assert obs.tolist() == [1.0, 2.0]
    assert reward == 3.0
    assert done is False
    assert info == {"micro": [4, 4]}
    assert game.get_state().tolist() == [9.0, 8.0]


def test_parameterized_joint_action_game_filters_agent_one_capabilities():
    caps = defaultdict(lambda: 1, {2: 0})
    game = ParameterizedJointActionGame(capabilities=caps, env=FakeMacroEnv())

    assert all(action[1] != 2 for action in game.legal_actions())
    assert (1, 0) in game.legal_actions()


def test_quantize_and_trajectory_lookup():
    s0 = np.array([0.123456, 1.0])
    s1 = np.array([2.0, 3.0])
    tree = {quantize(s0): {(1, 2): quantize(s1)}}

    assert quantize(s0, decimals=3) == (np.float64(0.123), np.float64(1.0))
    assert is_trajectory_in_tree(tree, [s0, s1]) is True
    assert is_trajectory_in_tree(tree, [s0, np.array([4.0, 5.0])]) is False


class TinyTreeGame:
    def __init__(self, state=0):
        self.state = state

    def reset(self):
        self.state = 0
        return np.array([0.0])

    def get_copy(self):
        return deepcopy(self)

    def legal_actions(self):
        return [(1, 2), (2, 1)]

    def step(self, action):
        self.state += sum(action)
        return np.array([float(self.state)]), 0.0, True, {}


def test_generate_tree_expands_to_requested_depth():
    tree = generate_tree(TinyTreeGame(), max_depth=1)

    assert quantize(np.array([0.0])) in tree
    assert set(tree[quantize(np.array([0.0]))]) == {(1, 2), (2, 1)}
    assert set(tree[quantize(np.array([0.0]))].values()) == {quantize(np.array([3.0]))}


def test_min_max_stats_normalizes_only_after_range_seen():
    stats = MinMaxStats()

    assert stats.normalize(5.0) == 5.0
    stats.update(2.0)
    stats.update(6.0)

    assert stats.normalize(4.0) == 0.5


def test_node_expand_sets_state_and_children():
    class Game:
        def legal_actions(self):
            return [(1, 2), (2, 1)]

    node = Node(prior=0.5)
    node.expand("obs", reward=1.0, done=False, game=Game(), initial_visit_count=3)

    assert node.expanded() is True
    assert node.value() == 0.0
    assert node.visit_count == 3
    assert set(node.children) == {(1, 2), (2, 1)}
    assert node.children[(1, 2)].action == (1, 2)


def test_node_add_exploration_noise_updates_priors():
    node = Node()
    node.children[(1, 2)] = Node(prior=1.0)
    node.children[(2, 1)] = Node(prior=1.0)

    node.add_exploration_noise(
        dirichlet_alpha=0.3,
        exploration_fraction=0.5,
        rng=np.random.default_rng(0),
    )

    priors = [child.prior for child in node.children.values()]
    assert all(0.5 <= prior <= 1.0 for prior in priors)
    assert priors[0] != priors[1]


def test_select_action_uses_visit_counts_for_zero_temperature():
    node = Node()
    node.children[(1, 2)] = Node()
    node.children[(2, 1)] = Node()
    node.children[(1, 2)].visit_count = 2
    node.children[(2, 1)].visit_count = 5
    rng = np.random.default_rng(0)

    action, info = select_action(node, temperature=0, rng=rng)

    assert action == (2, 1)
    assert info["values"] == {(1, 2): 2, (2, 1): 5}


def test_select_action_can_sample_with_temperature():
    node = Node()
    node.children[(1, 2)] = Node()
    node.children[(2, 1)] = Node()
    node.children[(1, 2)].visit_count = 1
    node.children[(2, 1)].visit_count = 3
    rng = np.random.default_rng(0)

    action, _ = select_action(node, temperature=float("inf"), rng=rng)

    assert tuple(action) in [(1, 2), (2, 1)]


def test_mcts_helpers_can_score_and_backpropagate_without_running_search():
    q_table = QTable(default_q_value=0.0)
    q_table.set_q_value(np.array([9.0, 8.0]), (1, 2), 3.0)
    q_table.set_q_value(np.array([9.0, 8.0]), (2, 1), 0.0)

    mcts = object.__new__(MCTS)
    mcts.config = MCTSAgentConfig()
    mcts.q_table = q_table
    mcts.get_action_bias = MCTS.get_action_bias.__get__(mcts, MCTS)
    game = JointActionGame(FakeMacroEnv())

    assert mcts.get_action_bias(game, (1, 2)) > mcts.get_action_bias(game, (2, 1))

    parent = Node()
    child = Node()
    parent.visit_count = 4
    parent.children = {(1, 2): child}
    parent.game = game
    stats = MinMaxStats()

    assert mcts.ucb_score(parent, (1, 2), child, stats) > 0

    mcts.backpropagate([parent, child], value=2.0, min_max_stats=stats)
    assert parent.visit_count == 5
    assert child.visit_count == 1
    assert parent.value_sum == pytest.approx(1.98)
    assert child.value_sum == pytest.approx(2.0)


def test_mcts_select_child_chooses_among_highest_ucb_actions(monkeypatch):
    mcts = object.__new__(MCTS)
    mcts.rng = np.random.default_rng(0)
    parent = Node()
    parent.children = {(1, 2): Node(), (2, 1): Node()}
    stats = MinMaxStats()
    monkeypatch.setattr(
        mcts,
        "ucb_score",
        lambda node, action, child, min_max_stats: 10 if action == (2, 1) else 1,
    )

    action, child = mcts.select_child(parent, stats)

    assert action == (2, 1)
    assert child is parent.children[(2, 1)]


class RolloutGame:
    def __init__(self, done_after_first_step=False):
        self.done_after_first_step = done_after_first_step
        self.steps = 0

    def get_copy(self):
        return RolloutGame(self.done_after_first_step)

    def legal_actions(self):
        return [(1, 2)]

    def step(self, action):
        self.steps += 1
        return np.array([self.steps]), 1.0, self.done_after_first_step, {}


def test_mcts_get_roll_out_preserves_paper_release_done_behavior():
    mcts = object.__new__(MCTS)
    mcts.rng = np.random.default_rng(0)

    value = MCTS.get_roll_out(
        mcts,
        RolloutGame(done_after_first_step=True),
        n=2,
        max_depth=3,
        discount=1.0,
    )

    assert value == 0.5


def test_mcts_agent_action_probability_uses_built_tree_visits():
    class ProbabilityGame:
        def legal_actions(self):
            return [(1, 2), (2, 1)]

    agent = object.__new__(MCTSAgent)
    agent.game = ProbabilityGame()
    root = Node()
    root.children[(1, 2)] = Node()
    root.children[(2, 1)] = Node()
    root.children[(1, 2)].visit_count = 3
    root.children[(2, 1)].visit_count = 1
    agent.result_node = root

    assert agent.get_action_probability(np.array([0.0]), (1, 2)) == 0.75
    assert agent.get_action_probability(np.array([0.0]), (9, 9)) == 0.0


def test_baseline_agent_uses_precomputed_q_table(monkeypatch):
    q_table = QTable(default_q_value=0.0)
    q_table.set_q_value(np.array([9.0, 8.0]), (1, 2), 0.0)
    q_table.set_q_value(np.array([9.0, 8.0]), (2, 1), 2.0)
    monkeypatch.setattr(
        "planners.baseline.QTable.load_from_file",
        lambda path: q_table,
    )
    game = JointActionGame(FakeMacroEnv())
    agent = BaselineAgent(game)

    assert agent.step(np.array([9.0, 8.0])) == (2, 1)
    assert agent.get_action_probability(np.array([9.0, 8.0]), (2, 1)) > 0.99


def test_priority_queue_returns_highest_priority_stably():
    queue = PriorityQueue()
    queue.push("first", priority=1)
    queue.push("second", priority=2)
    queue.push("third", priority=2)

    assert queue.pop(with_priority=True) == ("second", 2)
    assert queue.pop() == "third"
    assert len(queue) == 1


def test_plan_diversity_and_state_set_distance():
    plan_a = [Node(), Node()]
    plan_b = [Node(), Node()]
    for idx, node in enumerate(plan_a):
        node.observation = np.array([idx])
        node.children[(idx, idx + 1)] = Node()
    for idx, node in enumerate(plan_b):
        node.observation = np.array([idx + 1])
        node.children[(idx, idx + 1)] = Node()

    assert state_set_distance(plan_a, plan_a) == 0.0
    assert plan_diversity(plan_b, [plan_a]) == 0.5


def test_extract_plans_returns_action_sequences():
    root = Node()
    child_a = Node()
    child_a.action = (1, 2)
    child_b = Node()
    child_b.action = (2, 1)
    leaf_a = Node()
    leaf_a.action = (3, 4)
    leaf_b = Node()
    leaf_b.action = (4, 3)
    root.observation = np.array([0.0])
    child_a.observation = np.array([1.0])
    child_b.observation = np.array([2.0])
    root.children = {(1, 2): child_a, (2, 1): child_b}
    child_a.children = {(3, 4): leaf_a}
    child_b.children = {(4, 3): leaf_b}

    plans = extract_plans(root, k=2, diversity=0.0, max_depth=2, min_length=1)

    assert [(1, 2), (3, 4)] in plans
    assert [(2, 1), (4, 3)] in plans


def test_extract_plans_requires_max_depth():
    with pytest.raises(AssertionError, match="max_depth"):
        extract_plans(Node())
