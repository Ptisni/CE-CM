from collections import defaultdict

from method.simulation import DiverseSimulation, Simulation


class FakeParameterizedGame:
    instances = []

    def __init__(self, env, capabilities):
        self.env = env
        self.capabilities = capabilities
        self.closed = False
        self.step_count = 0
        type(self).instances.append(self)

    def reset(self):
        self.step_count = 0
        return "state-0"

    def step(self, action):
        self.step_count += 1
        return f"state-{self.step_count}", 1.0, self.step_count >= 2, {}

    def close(self):
        self.closed = True


class FakeAgent:
    def __init__(self, config, game):
        self.game = game

    def step(self, game, state, reward, done, output_debug_info):
        return ("action", "action"), {}


def test_simulation_builds_capability_map_and_returns_trajectory(monkeypatch):
    import method.simulation as simulation_module

    FakeParameterizedGame.instances = []
    monkeypatch.setattr(simulation_module, "pjag", FakeParameterizedGame)
    monkeypatch.setattr(simulation_module, "MCTSAgent", FakeAgent)

    sim = Simulation(env="env", capabilities=[1, 0, 1])
    trajectory = sim.simulate()

    assert trajectory == ["state-1", "state-2"]
    assert isinstance(FakeParameterizedGame.instances[0].capabilities, defaultdict)
    assert FakeParameterizedGame.instances[0].capabilities[1] == 0
    assert FakeParameterizedGame.instances[0].capabilities[0] == 1
    assert FakeParameterizedGame.instances[0].closed is True


def test_diverse_simulation_extracts_and_replays_plans(monkeypatch):
    import method.simulation as simulation_module

    FakeParameterizedGame.instances = []
    monkeypatch.setattr(simulation_module, "pjag", FakeParameterizedGame)
    monkeypatch.setattr(simulation_module, "mcts", lambda game: ("root", 2, [("unused",)]))
    monkeypatch.setattr(
        simulation_module,
        "extract_plans",
        lambda root, diversity, k, max_depth: [[("a", "b"), ("c", "d")]],
    )

    sim = DiverseSimulation(env="env", capabilities=[0, 1])
    trajectories = sim.simulate(diversity=0.4)

    assert trajectories == [["state-1", "state-2"]]
    assert FakeParameterizedGame.instances[0].capabilities[0] == 0
    assert FakeParameterizedGame.instances[0].capabilities[1] == 1
    assert FakeParameterizedGame.instances[0].closed is True
