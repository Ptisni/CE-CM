import importlib
import sys

import numpy as np


def import_experiment_module(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "precompute").mkdir(exist_ok=True)
    sys.modules.pop(name, None)
    return importlib.import_module(name)


def test_agent_experiment_plan_legality_counts_restricted_second_agent_actions(tmp_path, monkeypatch):
    agent_experiment = import_experiment_module("agent_experiment", tmp_path, monkeypatch)

    plan = [(0, 1), (2, 10), (3, 2), (4, 0)]
    caps = [1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0]

    assert agent_experiment.check_plan_legality(plan, caps) == 2


def test_agent_experiment_setup_envs_converts_capability_keys(tmp_path, monkeypatch):
    module = import_experiment_module("agent_experiment", tmp_path, monkeypatch)
    captured = {}

    def fake_make(name, **kwargs):
        captured["name"] = name
        captured["kwargs"] = kwargs
        return "env"

    class FakeGame:
        def __init__(self, env, capabilities):
            captured["env"] = env
            captured["capabilities"] = capabilities

    monkeypatch.setattr(module.gym, "make", fake_make)
    monkeypatch.setattr(module, "pjag", FakeGame)

    env, game = module.setup_envs(
        {
            "rewardDict": {"correct delivery": 1},
            "capabilities": {"1": 0, "8": 0},
        },
        "level1-lot",
    )

    assert env == "env"
    assert isinstance(game, FakeGame)
    assert captured["name"] == "Overcooked-Macro-Actions-v0"
    assert captured["kwargs"]["map_file"] == "level1-lot.txt"
    assert captured["kwargs"]["disable_env_checker"] is True
    assert captured["capabilities"][1] == 0
    assert captured["capabilities"][8] == 0
    assert captured["capabilities"][0] == 1


def test_agent_experiment_setup_belief_game_uses_belief_vector(tmp_path, monkeypatch):
    module = import_experiment_module("agent_experiment", tmp_path, monkeypatch)
    captured = {}

    monkeypatch.setattr(module.gym, "make", lambda *args, **kwargs: "env")

    class FakeGame:
        def __init__(self, env, capabilities):
            captured["capabilities"] = capabilities

    monkeypatch.setattr(module, "pjag", FakeGame)

    module.setup_belief_game([1, 0, 1], "level1-lot")

    assert captured["capabilities"][0] == 1
    assert captured["capabilities"][1] == 0
    assert captured["capabilities"][2] == 1


def test_agent_experiment_get_ground_truth_rollout_uses_cached_plan(tmp_path, monkeypatch):
    module = import_experiment_module("agent_experiment", tmp_path, monkeypatch)
    plan_dir = tmp_path / "precompute" / "plans"
    monkeypatch.setattr(module, "PLAN_PATH", str(plan_dir) + "/")
    np.save(plan_dir / "level1-lot-2.npy", {"trajectory": ["obs"], "plan": [(1, 2)]})
    monkeypatch.setattr(module, "setup_envs", lambda type_dict, env_name: ("env", "game"))
    monkeypatch.setattr(
        module,
        "rollout",
        lambda game: (_ for _ in ()).throw(AssertionError("rollout should not run")),
    )

    obs, plan, env = module.get_ground_truth_rollout({"type": 2}, "level1-lot")

    assert obs == ["obs"]
    assert plan == [(1, 2)]
    assert env == "env"


def test_agent_experiment_get_ground_truth_rollout_saves_new_plan(tmp_path, monkeypatch):
    module = import_experiment_module("agent_experiment", tmp_path, monkeypatch)
    plan_dir = tmp_path / "precompute" / "plans"
    monkeypatch.setattr(module, "PLAN_PATH", str(plan_dir) + "/")
    monkeypatch.setattr(module, "setup_envs", lambda type_dict, env_name: ("env", "game"))
    monkeypatch.setattr(module, "rollout", lambda game: (["obs"], [(1, 2)]))

    obs, plan, env = module.get_ground_truth_rollout({"type": 3}, "level1-lot")

    assert obs == ["obs"]
    assert plan == [(1, 2)]
    assert env == "env"
    saved = np.load(plan_dir / "level1-lot-3.npy", allow_pickle=True).item()
    assert saved == {"trajectory": ["obs"], "plan": [(1, 2)]}


def test_agent_experiment_evaluate_methods_counts_corrections_and_illegal_actions(tmp_path, monkeypatch):
    module = import_experiment_module("agent_experiment", tmp_path, monkeypatch)

    class FakeBaselineAgent:
        def __init__(self, game):
            pass

        def step(self, state):
            return (0, 1)

    class FakeMCTSAgent:
        def __init__(self, config, game):
            pass

        def step(self, game, state, reward, done, output_debug_info=False):
            return (0, 2), None

    class FakeGame:
        def __init__(self):
            self.steps = 0

        def reset(self):
            return "state"

        def step(self, action):
            self.steps += 1
            return f"state-{self.steps}", 0, False, {}

    monkeypatch.setattr(module, "BaselineAgent", FakeBaselineAgent)
    monkeypatch.setattr(module, "MCTSAgent", FakeMCTSAgent)

    result = module.evaluate_methods(
        method_game=FakeGame(),
        baseline_game=FakeGame(),
        plan=[(0, 2), (0, 3)],
        gt_capabilities=[1, 0, 0, 1],
    )

    assert result == {
        "m_illegal": 2,
        "b_illegal": 2,
        "m_corrections": 1,
        "b_corrections": 2,
    }


def test_agent_experiment_baseline_and_method_plan_use_supplied_agents(tmp_path, monkeypatch):
    module = import_experiment_module("agent_experiment", tmp_path, monkeypatch)

    class FakeEnv:
        def __init__(self):
            self.steps = 0
            self.closed = False

        def reset(self):
            self.steps = 0
            return "state"

        def step(self, action):
            self.steps += 1
            return f"state-{self.steps}", 1.0, self.steps >= 2, {}

        def close(self):
            self.closed = True

    class FakeBaselineAgent:
        def __init__(self, env):
            pass

        def step(self, state):
            return (0, 1)

    class FakeMCTSAgent:
        def __init__(self, config, env):
            pass

        def step(self, env, state, reward, done, output_debug_info=False):
            return (0, 2), None

    monkeypatch.setattr(module, "BaselineAgent", FakeBaselineAgent)
    monkeypatch.setattr(module, "MCTSAgent", FakeMCTSAgent)

    baseline_env = FakeEnv()
    method_env = FakeEnv()

    assert module.baseline_plan(baseline_env) == [(0, 1), (0, 1)]
    assert baseline_env.closed is True
    assert module.method_plan(method_env) == [(0, 2), (0, 2)]
    assert method_env.closed is True


def test_changing_capabilities_plan_legality_matches_agent_experiment(tmp_path, monkeypatch):
    module = import_experiment_module("changing_capabilities_experiment", tmp_path, monkeypatch)

    plan = [(0, 1), (2, 10), (3, 2), (4, 0)]
    caps = [1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0]

    assert module.check_plan_legality(plan, caps) == 2


def test_changing_capabilities_baseline_plan_uses_supplied_agent(tmp_path, monkeypatch):
    module = import_experiment_module("changing_capabilities_experiment", tmp_path, monkeypatch)

    class FakeEnv:
        def __init__(self):
            self.steps = 0
            self.closed = False

        def reset(self):
            return "state"

        def step(self, action):
            self.steps += 1
            return "state", 1.0, self.steps >= 1, {}

        def close(self):
            self.closed = True

    class FakeBaselineAgent:
        def __init__(self, env):
            pass

        def step(self, state):
            return (0, 1)

    monkeypatch.setattr(module, "BaselineAgent", FakeBaselineAgent)
    env = FakeEnv()

    assert module.baseline_plan(env) == [(0, 1)]
    assert env.closed is True


def test_human_experiment_calculate_params_majority_vote():
    from human_experiment import calculate_params

    assert calculate_params([[1, 0, 1], [0, 0, 1], [1, 1, 0]]) == [1, 0, 1]


def test_human_experiment_setup_env_applies_restricted_actions(monkeypatch):
    import human_experiment

    captured = {}

    def fake_make(name, **kwargs):
        captured["name"] = name
        captured["kwargs"] = kwargs
        return "env"

    monkeypatch.setattr(human_experiment.gym, "make", fake_make)

    env = human_experiment.setup_env(
        {
            "rewardDict": {"correct delivery": 1},
            "restricted_actions": ["chop", "deliver"],
        },
        "level1-lot",
    )

    assert env == "env"
    assert captured["kwargs"]["map_file"] == "level1-lot.txt"
    assert captured["kwargs"]["restricted_actions"]["chop"] == 1
    assert captured["kwargs"]["restricted_actions"]["deliver"] == 1
    assert captured["kwargs"]["restricted_actions"]["tomato"] == 0
    assert captured["kwargs"]["disable_env_checker"] is True


def test_human_experiment_get_rollout_closes_interface(monkeypatch):
    import human_experiment

    class FakeInterface:
        def __init__(self, env, save):
            self.env = env
            self.save = save
            self.state_traj = ["tree-state"]
            self.planner_env = "planner-env"
            self.closed = False
            self.calls = 0

        def loop(self):
            self.calls += 1
            return f"obs-{self.calls}", [1.0], self.calls >= 1, {}

        def close(self):
            self.closed = True
            closed.append(self.closed)

    closed = []
    monkeypatch.setattr(human_experiment, "setup_env", lambda type_dict, env_name: "env")
    monkeypatch.setattr(human_experiment, "OvercookedMacroInterfaceBaseline", FakeInterface)

    trajectory, state_trajectory, planner_env = human_experiment.get_rollout({}, "level1", save=True)

    assert trajectory == ["obs-1"]
    assert state_trajectory == ["tree-state"]
    assert planner_env == "planner-env"
    assert closed == [True]


def test_save_helpers_write_incrementing_json(tmp_path, monkeypatch):
    module = import_experiment_module("agent_experiment", tmp_path, monkeypatch)

    assert module._save({"value": 1}) == "0000"
    assert module._save({"value": 2}) == "0001"
    assert (tmp_path / "agent_experiment_results" / "0000").read_text().strip().startswith("{")


def test_human_data_offline_eval_imports_without_running_sweep(monkeypatch):
    calls = []
    monkeypatch.setattr(np, "load", lambda *args, **kwargs: calls.append(args))

    sys.modules.pop("human_data_offline_eval", None)
    module = importlib.import_module("human_data_offline_eval")

    assert callable(module.run_eval)
    assert calls == []
