from utils.gym_compat import reset_env, step_env


class ResetEnv:
    def __init__(self, output):
        self.output = output

    def reset(self):
        return self.output


class StepEnv:
    def __init__(self, output):
        self.output = output

    def step(self, action):
        self.action = action
        return self.output


def test_reset_env_accepts_gymnasium_output():
    assert reset_env(ResetEnv(("obs", {"seed": 1}))) == "obs"


def test_reset_env_accepts_legacy_output():
    assert reset_env(ResetEnv("obs")) == "obs"


def test_step_env_collapses_terminated_and_truncated_flags():
    env = StepEnv(("obs", 1.0, False, True, {"x": 1}))

    assert step_env(env, "action") == ("obs", 1.0, True, {"x": 1})
    assert env.action == "action"


def test_step_env_accepts_legacy_output():
    assert step_env(StepEnv(("obs", 1.0, False, {"x": 1})), "action") == (
        "obs",
        1.0,
        False,
        {"x": 1},
    )
