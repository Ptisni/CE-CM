import os
import sys
import inspect
import pytest

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

from cecm.environment import Environment as Env
from cecm.environment import ParameterisedEnvironment as PE

CECM_CONFIG = {
    "samples": 1,
    "threshold": 0.24,
    "verbose": False,
    "parallel": False,
}

def test_get_new_interactions():
    env = Env.from_config("only_wash.json", CECM_CONFIG)
    env.sample_new_interaction()
    # store the problem file contents
    with open(env.problem_path, 'r') as f:
        original = f.read()

    env.sample_new_interaction()
    # store the problem file contents
    with open(env.problem_path, 'r') as f:
        new = f.read()

    assert original != new

def test_simulation():
    env = Env.from_config("only_wash.json", CECM_CONFIG)
    env.sample_new_interaction()
    human_plan, robot_plan, _, _ = env.get_plans_from_agents()
    if human_plan is None or robot_plan is None:
        pytest.skip("POPF planner unavailable or no plan found")
    state_strs = [env.simulation.get_state_str()]
    while len(human_plan) != 0 and len(robot_plan) != 0:
        robot_action, _ = env.robot.get_action()
        human_action, _ = env.human.get_action()
        new_state, success = env.step(robot_action[1], human_action[1])
        print("State: ", env.simulation.get_state_str())
        state_strs.append(env.simulation.get_state_str())
    print(state_strs)
    print("Using trace analysis")
    [print("State: ", env.simulation.get_str_from_state(state)) for state in env.trace]

    assert [state_strs[i] == env.simulation.get_str_from_state(state) for i, state in enumerate(env.trace)]
