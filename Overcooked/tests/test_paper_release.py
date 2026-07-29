from pathlib import Path

import pytest


def test_human_study_interface_imports_from_project():
    import human_study.overcooked_interface as overcooked_interface

    assert hasattr(overcooked_interface, "OvercookedMacroInterfaceBaseline")


def test_human_data_offline_eval_import_has_no_side_effects():
    import human_data_offline_eval

    assert callable(human_data_offline_eval.run_eval)


def test_q_table_missing_cache_error_is_actionable(tmp_path):
    from precompute.q_table import QTable

    missing = tmp_path / "missing-policy.npy"
    with pytest.raises(FileNotFoundError, match="Q-table cache not found"):
        QTable.load_from_file(str(missing))


def test_cached_learner_missing_cache_error_is_actionable():
    from method.method import CachedLearner

    learner = CachedLearner(capabilities=[0] * 10, parallel=False)
    with pytest.raises(FileNotFoundError, match="Rollout cache not found"):
        learner._load_env("definitely_missing_level")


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

    learner = method_module.Learner(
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


def test_environment_source_documents_external_checkout():
    pyproject = Path("pyproject.toml").read_text()
    source_line = next(
        line for line in pyproject.splitlines()
        if line.startswith("gym-macro-overcooked =")
    )

    assert 'git = "https://github.com/Ptisni/gym-macro-overcooked.git"' in source_line
    assert 'tag = "paper-release"' in source_line
    assert "path =" not in source_line
    assert "editable" not in source_line


def test_project_targets_gymnasium_and_modern_python():
    pyproject = Path("pyproject.toml").read_text()

    assert 'requires-python = ">=3.11,<3.12"' in pyproject
    assert '"gymnasium>=1.2,<2"' in pyproject
    assert '"gym==' not in pyproject
