from collections import defaultdict

import numpy as np

from precompute.q_table import QTable, QTrainer, ReplayBuffer, Transition
from precompute.precompute_rollouts import get_diverse_rollout, get_rollout, get_samples
from precompute.precompute_trees import get_samples as get_tree_samples, get_tree


def test_q_table_stores_defaults_best_actions_and_round_trips(tmp_path):
    q_table = QTable(default_q_value=0.25)
    state = np.array([1.0, 2.0])

    assert q_table.get_q_value(state, (0, 1)) == 0.25
    q_table.set_q_value(state, (0, 1), 1.5)
    q_table.set_q_value(state, (1, 0), 0.5)

    assert state in q_table
    assert q_table.get_best_action(state) == ((0, 1), 1.5)
    assert len(q_table.get_all_states()) == 1

    path = tmp_path / "q.npy"
    q_table.save_to_file(path)
    loaded = QTable.load_from_file(path)

    assert loaded.default_q_value == 0.25
    assert loaded.get_q_value(state, (0, 1)) == 1.5
    assert loaded.get_q_value(np.array([9.0]), (9, 9)) == 0.25


def test_replay_buffer_deduplicates_transitions_and_samples():
    buffer = ReplayBuffer(capacity=10)
    transition = Transition(
        np.array([1.0]),
        (0, 1),
        1.0,
        np.array([2.0]),
        False,
    )

    buffer.add(transition)
    buffer.add(transition)

    assert len(buffer) == 1
    assert buffer.sample(5) == [transition]
    assert buffer.get_all_transitions() == [transition]


class FakeTrainerEnv:
    def __init__(self):
        self.action_space = type("ActionSpace", (), {"nvec": (2, 2)})()


def make_trainer(tmp_path):
    return QTrainer(
        env=FakeTrainerEnv(),
        eval_env=FakeTrainerEnv(),
        q_table=QTable(default_q_value=0.0),
        task_name="task",
        learning_rate=0.5,
        gamma=0.5,
        greedy_ratio=1,
        softmax_ratio=1,
        random_ratio=2,
        log_dir=str(tmp_path / "logs"),
        viz_dir=str(tmp_path / "viz"),
    )


def test_q_trainer_action_helpers_and_schedules(tmp_path):
    trainer = make_trainer(tmp_path)
    state = np.array([0.0])
    trainer.q_table.set_q_value(state, (1, 0), 2.0)
    trainer.q_table.set_q_value(state, (0, 1), 1.0)

    assert trainer.all_actions == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert trainer._convert_available_actions(([1], [0, 1])) == [(1, 0), (1, 1)]
    assert trainer._convert_available_actions(None) == trainer.all_actions
    assert trainer._greedy_action(state, [(0, 1), (1, 0)]) == (1, 0)
    assert trainer._should_evaluate(0) is False
    assert trainer._should_save(0) is False
    assert trainer._steps_to_next_eval(10) == -1

    trainer.eval_frequency = 5
    trainer.save_frequency = 4
    assert trainer._should_evaluate(10) is True
    assert trainer._should_save(8) is True
    assert trainer._steps_to_next_eval(12) == 3


def test_q_trainer_update_q_value_uses_next_available_actions(tmp_path):
    trainer = make_trainer(tmp_path)
    state = np.array([0.0])
    next_state = np.array([1.0])
    trainer.q_table.set_q_value(next_state, (0, 1), 4.0)
    trainer.q_table.set_q_value(next_state, (1, 1), 1.0)

    td_error = trainer._update_q_value(
        state,
        (0, 0),
        reward=2.0,
        next_state=next_state,
        done=False,
        next_available_actions=([0], [1]),
    )

    assert td_error == 4.0
    assert trainer.q_table.get_q_value(state, (0, 0)) == 2.0


def test_q_trainer_update_q_value_uses_terminal_reward(tmp_path):
    trainer = make_trainer(tmp_path)
    state = np.array([0.0])

    td_error = trainer._update_q_value(
        state,
        (0, 0),
        reward=3.0,
        next_state=np.array([1.0]),
        done=True,
    )

    assert td_error == 3.0
    assert trainer.q_table.get_q_value(state, (0, 0)) == 1.5


class EvalEnv:
    def __init__(self):
        self.step_count = 0
        self.action_space = type("ActionSpace", (), {"nvec": (2, 2)})()

    def reset(self):
        self.step_count = 0
        return [np.array([0.0])], {}

    def get_avail_macro_actions(self):
        return ([0, 1], [0, 1])

    def step(self, action):
        self.step_count += 1
        return [np.array([float(self.step_count)])], 1.0, self.step_count >= 2, {
            "available_actions": ([0], [0])
        }


def test_q_trainer_evaluate_policy_restores_action_ratios(tmp_path):
    trainer = QTrainer(
        env=EvalEnv(),
        eval_env=EvalEnv(),
        q_table=QTable(default_q_value=0.0),
        task_name="task",
        greedy_ratio=1,
        softmax_ratio=2,
        random_ratio=1,
        log_dir=str(tmp_path / "logs"),
        viz_dir=str(tmp_path / "viz"),
    )
    original_ratios = (trainer.greedy_ratio, trainer.softmax_ratio, trainer.random_ratio)

    result = trainer._evaluate_policy(num_episodes=1, deterministic=True)

    assert result["mean_reward"] == 2.0
    assert result["success_rate"] == 1.0
    assert (trainer.greedy_ratio, trainer.softmax_ratio, trainer.random_ratio) == original_ratios


def test_precompute_get_samples_exhaustive_and_resampled():
    assert get_samples(num_samples=10, dim=2) == [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert len(get_samples(num_samples=2, dim=3)) == 2
    assert len(get_samples(num_samples=2, dim=3, resample=True, n_resample=2)) == 6
    assert get_tree_samples(num_samples=10, dim=2) == [[0, 0], [0, 1], [1, 0], [1, 1]]


def test_precompute_rollout_helpers_flatten_simulation_outputs(monkeypatch):
    import precompute.precompute_rollouts as rollouts_module

    class FakeSimulation:
        def __init__(self, env, capabilities):
            self.env = env
            self.capabilities = capabilities

        def simulate(self):
            return [[1.0, 2.0], [3.0, 4.0]]

    class FakeDiverseSimulation(FakeSimulation):
        def simulate(self, diversity):
            self.diversity = diversity
            return [[[1.0, 2.0]], [[3.0, 4.0]]]

    monkeypatch.setattr(rollouts_module, "Simulation", FakeSimulation)
    monkeypatch.setattr(rollouts_module, "DiverseSimulation", FakeDiverseSimulation)

    sample, trace = get_rollout([1, 0], "env")
    diverse_sample, traces = get_diverse_rollout([0, 1], "env", diversity=0.5)

    assert sample == [1, 0]
    assert trace.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert diverse_sample == [0, 1]
    assert [trace.tolist() for trace in traces] == [[1.0, 2.0], [3.0, 4.0]]


def test_precompute_get_tree_wraps_sample_as_capabilities(monkeypatch):
    import precompute.precompute_trees as trees_module

    captured = {}

    class FakePJAG:
        def __init__(self, capabilities, env):
            captured["capabilities"] = capabilities
            captured["env"] = env

    def fake_generate_tree(env, depth):
        captured["depth"] = depth
        return {"root": {"action": "leaf"}}

    monkeypatch.setattr(trees_module, "pjag", FakePJAG)
    monkeypatch.setattr(trees_module, "generate_tree", fake_generate_tree)

    sample, tree = get_tree([1, 0, 1], env="env", depth=3)

    assert sample == [1, 0, 1]
    assert tree == {"root": {"action": "leaf"}}
    assert dict(captured["capabilities"]) == {0: 1, 1: 0, 2: 1}
    assert isinstance(captured["capabilities"], defaultdict)
    assert captured["env"] == "env"
    assert captured["depth"] == 3
