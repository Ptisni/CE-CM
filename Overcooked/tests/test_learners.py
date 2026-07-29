import numpy as np
import pytest

from method.method import CachedLearner, Learner


def test_sample_generates_binary_vectors_with_expected_shape():
    learner = Learner(dim=3, samples=20, parallel=False)

    samples = learner._sample()

    assert len(samples) == 20
    assert all(len(sample) == 3 for sample in samples)
    assert {value for sample in samples for value in sample} <= {0, 1}


def test_losses_equalize_trace_and_observation_lengths():
    learner = Learner(dim=2, samples=1, parallel=False)
    trace = np.array([1.0, 0.0, 1.0, 0.0])
    observation = np.array([1.0, 0.0])

    assert learner._jaccard_loss(trace, observation) == 0.0
    assert learner._euclidean_loss(np.array([1.0]), observation) == 0.0
    assert learner._cosine_loss(trace, observation) == 0.0


def test_calculate_params_majority_votes_accepted_constraints():
    learner = Learner(dim=3, samples=1, parallel=False)
    learner.possible_constraints = [[1, 0, 1], [1, 1, 0], [0, 1, 1]]

    assert learner._calculate_params() == [1, 1, 1]


def test_do_kde_calculations_returns_highest_scoring_constraint():
    learner = Learner(dim=2, samples=1, kde=True, parallel=False)
    learner.possible_constraints = [[1, 0], [0, 1]]

    class FakeKDE:
        def __init__(self, scores):
            self.scores = scores

        def score_samples(self, samples):
            assert samples.tolist() == learner.possible_constraints
            return self.scores

    learner.kdes = [FakeKDE(np.array([0.1, 0.3])), FakeKDE(np.array([0.2, 0.4]))]

    assert learner._do_kde_calculations() == [0, 1]


def test_rejection_sampling_accepts_close_simulated_trace(monkeypatch):
    import method.method as method_module

    class FakeSimulation:
        def __init__(self, env, capabilities):
            self.env = env
            self.capabilities = capabilities

        def simulate(self):
            return [[1.0, 0.0]]

    monkeypatch.setattr(method_module, "Simulation", FakeSimulation)
    learner = Learner(dim=2, samples=1, threshold=0.01, parallel=False)

    sample, loss = learner._rejection_sampling([1, 0], env="env", observation=[[1.0, 0.0]])

    assert sample == [1, 0]
    assert loss == 0.0


def test_rejection_sampling_rejects_missing_trace(monkeypatch):
    import method.method as method_module

    class FakeSimulation:
        def __init__(self, env, capabilities):
            pass

        def simulate(self):
            return None

    monkeypatch.setattr(method_module, "Simulation", FakeSimulation)
    learner = Learner(dim=2, samples=1, parallel=False)

    assert learner._rejection_sampling([1, 0], env="env", observation=[]) == (None, 1.0)


def test_online_diverse_learner_passes_diversity(monkeypatch):
    import method.method as method_module

    calls = []

    class FakeDiverseSimulation:
        def __init__(self, env, capabilities):
            self.env = env
            self.capabilities = capabilities

        def simulate(self, diversity):
            calls.append(diversity)
            return [[[1.0, 0.0]]]

    monkeypatch.setattr(method_module, "DiverseSimulation", FakeDiverseSimulation)

    learner = Learner(
        dim=2,
        samples=1,
        threshold=0.01,
        diverse=True,
        parallel=False,
        diversity=0.42,
    )
    learner._sample = lambda: [[1, 0]]

    learner.learn(env=None, observation=[[1.0, 0.0]])

    assert calls == [0.42]
    assert learner.best_params == [1, 0]


def test_learn_sets_best_params_from_accepted_online_samples(monkeypatch):
    learner = Learner(dim=2, samples=2, threshold=0.01, parallel=False)
    learner._sample = lambda: [[1, 0], [0, 1]]
    learner._rejection_sampling = lambda sample, env, observation: (
        sample if sample == [1, 0] else None,
        0.0 if sample == [1, 0] else 1.0,
    )

    learner.learn(env="env", observation=[[1.0, 0.0]])

    assert learner.best_params == [1, 0]
    assert learner.learner_updates == 1


def test_learn_sets_no_best_params_when_no_samples_are_accepted():
    learner = Learner(dim=2, samples=1, threshold=0.01, parallel=False)
    learner._sample = lambda: [[1, 0]]
    learner._rejection_sampling = lambda sample, env, observation: (None, 1.0)

    learner.learn(env="env", observation=[[1.0, 0.0]])

    assert learner.best_params is None
    assert learner.learner_updates == 0


def test_cached_learner_missing_cache_error_is_actionable():
    learner = CachedLearner(capabilities=[0] * 10, parallel=False)

    with pytest.raises(FileNotFoundError, match="Rollout cache not found"):
        learner._load_env("definitely_missing_level")


def test_cached_learner_missing_diverse_cache_error_is_actionable():
    learner = CachedLearner(capabilities=[0] * 10, diverse=True, diversity=0.25)

    with pytest.raises(FileNotFoundError, match="Diverse rollout cache not found"):
        learner._load_env("definitely_missing_level")


def test_cached_learner_learns_from_rollout_cache(tmp_path, monkeypatch):
    cache_dir = tmp_path / "precompute" / "rollouts"
    cache_dir.mkdir(parents=True)
    np.save(
        cache_dir / "level.npy",
        {
            (1, 0): np.array([1.0, 0.0]),
            (0, 1): np.array([0.0, 1.0]),
        },
    )
    monkeypatch.chdir(tmp_path)

    learner = CachedLearner(capabilities=[0, 0], threshold=0.01, parallel=False)
    learner.learn("level", [[1.0, 0.0]])

    assert learner.best_params == [1, 0]
    assert learner.possible_constraints == [(1, 0)]


def test_cached_learner_learns_from_diverse_rollout_cache(tmp_path, monkeypatch):
    cache_dir = tmp_path / "precompute" / "diverse_rollouts"
    cache_dir.mkdir(parents=True)
    np.save(
        cache_dir / "level_0.35.npy",
        {
            (1, 0): [np.array([0.0, 1.0]), np.array([1.0, 0.0])],
            (0, 1): [np.array([0.0, 1.0])],
        },
    )
    monkeypatch.chdir(tmp_path)

    learner = CachedLearner(
        capabilities=[0, 0],
        threshold=0.01,
        diverse=True,
        diversity=0.35,
        parallel=False,
    )
    learner.learn("level", [[1.0, 0.0]])

    assert learner.best_params == [1, 0]
    assert learner.possible_constraints == [(1, 0)]
