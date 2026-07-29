import os
import sys
import inspect
import numpy as np
import pytest

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

from cecm.learner import Learner
from cecm.environment import Environment as Env
from cecm.environment import ParameterisedEnvironment as PE
from cecm.pddl_editor import get_all_possible_capabilities
import random

CECM_CONFIG = {
    "samples": 1,
    "threshold": 0.24,
    "verbose": False,
    "parallel": False,
}

def test_loss_function():
    # get a plan from the environment
    env=Env.from_config("only_wash.json", CECM_CONFIG, verbose=False)
    env.sample_new_interaction()
    start = env.simulation.get_state()
    human_plan, robot_plan, _, _ = env.get_plans_from_agents()
    if human_plan is None or robot_plan is None:
        pytest.skip("POPF planner unavailable or no plan found")
    # get a trace from the environment
    print("Plan 1")
    while len(human_plan) != 0 and len(robot_plan) != 0:
        robot_action, _ = env.robot.get_action()
        human_action, _ = env.human.get_action()
        new_state, success = env.step(robot_action[1], human_action[1])
        print(env.simulation.get_state_str())
    trace = env.trace
    actions = get_all_possible_capabilities()
    beliefs = {action: random.choice([0, 1]) for action in actions}
    # beliefs is a list of all the actions for which value is 1:
    beliefs = [v for k, v in beliefs.items()]
    other_env = PE.from_params(domain=env.domain_path, problem=env.problem_path, robot_beliefs=beliefs, start_state=start, goal_state= env.trace[-1])
    print(other_env.human_actions)
    with open(other_env.robot_problem_path, "r") as f:
        print(f.read())
    trace_2 = other_env.simulate()
    trace_vector_2 = [state.logical for state in trace_2[:len(trace)]]
    trace_vector_2 = np.hstack(trace_vector_2)
    trace_vector = [state.logical for state in trace]
    trace_vector = np.hstack(trace_vector)
    learner = Learner(env, dim=len(beliefs), samples=1)
    loss = learner._jaccard_loss(trace_vector, trace_vector_2)
    print(loss)
    assert loss != 0

def test_loss_function_same_trace_same_planner():
    # get a plan from the environment
    env=Env.from_config("only_wash.json", CECM_CONFIG)
    env.sample_new_interaction()
    start = env.simulation.get_state()
    human_plan, robot_plan, _, _ = env.get_plans_from_agents()
    if human_plan is None or robot_plan is None:
        pytest.skip("POPF planner unavailable or no plan found")
    # get a trace from the environment
    print("Plan 1")
    while len(human_plan) != 0 and len(robot_plan) != 0:
        robot_action, _ = env.robot.get_action()
        human_action, _ = env.human.get_action()
        new_state, success = env.step(robot_action[1], human_action[1])
        print(env.simulation.get_state_str())
    trace = env.trace
    trace_2 = env.trace

    trace_vector = [state.logical for state in trace]
    trace_vector = np.hstack(trace_vector)
    trace_vector_2 = [state.logical for state in trace_2]
    trace_vector_2 = np.hstack(trace_vector_2)

    learner = Learner(env, dim=5, samples=1)
    loss = learner._jaccard_loss(trace_vector, trace_vector_2)
    print(loss)
    assert loss == 0


def test_loss_function_same_trace_different_planner():
    # get a plan from the environment
    env=Env.from_config("only_wash.json", CECM_CONFIG)
    env.sample_new_interaction()
    with open(env.human_problem_path, "r") as f:
        print(f.read())
    start = env.simulation.get_state()
    human_plan, robot_plan, _, _ = env.get_plans_from_agents()
    if human_plan is None or robot_plan is None:
        pytest.skip("POPF planner unavailable or no plan found")
    # get a trace from the environment
    print("Plan 1")
    print(env.simulation.get_state_str()) 
    while len(human_plan) != 0 and len(robot_plan) != 0:
        robot_action, _ = env.robot.get_action()
        human_action, _ = env.human.get_action()
        new_state, success = env.step(robot_action[1], human_action[1])
    trace = env.trace
    [print(env.simulation.get_str_from_state(state)) for state in trace]
    actions = env.human_actions
    print(actions)
    beliefs = env.beliefs_2_vect(env.str_to_beliefs(actions))
    print(beliefs)
    other_env = PE.from_params(domain=env.domain_path, problem=env.problem_path, robot_beliefs=beliefs, start_state=start, goal_state= env.trace[-1], change_goal=False)
    print(other_env.robot_problem_path)
    with open(other_env.robot_problem_path, "r") as f:
        print(f.read())
    trace_2 = other_env.simulate()
    [print(other_env.simulation.get_str_from_state(state)) for state in trace_2]
    trace_vector_2 = [state.logical for state in trace_2[:len(trace)]]
    trace_vector_2 = np.hstack(trace_vector_2)
    trace_vector = [state.logical for state in trace]
    trace_vector = np.hstack(trace_vector)
    learner = Learner(env, dim=5, samples=1)
    loss = learner._jaccard_loss(trace_vector, trace_vector_2)
    print(loss)
    assert loss == 0

def test_belief_update():
    #TODO
    pass
