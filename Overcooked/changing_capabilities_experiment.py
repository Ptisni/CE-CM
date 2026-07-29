import gymnasium as gym
from planners.game import ParameterizedJointActionGame as pjag
import gym_macro_overcooked # needs to be imported in order to register the environments
from planners.mcts_puct import MCTSAgent, MCTSAgentConfig
from collections import defaultdict
from method.method import Learner, CachedLearner
from precompute.q_table import QTable # for some reason this is needed for pickling to work correctly
import time
import json
import argparse
import os
import random
from planners.baseline import BaselineAgent
import numpy as np
from utils.gym_compat import reset_env, step_env
#               0          1              2             3            4               5              6                7             8          9      10                11      12     13      14
actionName = ["stay", "get tomato", "get lettuce", "get onion", "get plate 1", "get plate 2", "go to knife 1", "go to knife 2", "deliver", "chop", "go to counter", "right", "down", "left", "up"]
# this is only here for printing purposes, if we want to remove it it needs to be somewhere else

EXP_PATH = "changing_capabilities_experiment_results/"
PLAN_PATH = "precompute/plans/"

if not os.path.exists(EXP_PATH):
    os.mkdir(EXP_PATH)

if not os.path.exists(PLAN_PATH):
    os.mkdir(PLAN_PATH)

def setup_envs(type_dict: dict, env_name: str):
    env_params = {
                    'rewardDict': type_dict["rewardDict"],
                    'map_file': env_name + '.txt',
                    'debug': False,
                    'restricted_actions': defaultdict(lambda: 0),  # no restrictions
                    'max_steps': 20,
                }
    env = gym.make('Overcooked-Macro-Actions-v0', **env_params, disable_env_checker=True)

    caps = defaultdict(lambda: 1)
    type_caps = {int(k): v for k, v in type_dict["capabilities"].items()}
    caps.update(type_caps)
    game = pjag(env=env, capabilities=caps)

    return env, game

def setup_belief_game(belief: list, env_name: str):
    """
    Setup the environment with a belief vector.
    """
    env_params = {
                    'rewardDict': {"chopped": 0.5, "correct delivery": 1, "wrong delivery": -1, "step penalty": 0},
                    'map_file': env_name + '.txt',
                    'debug': False,
                    'restricted_actions': defaultdict(lambda: 0),  # no restrictions
                    'max_steps': 20,
                }
    env = gym.make('Overcooked-Macro-Actions-v0', **env_params, disable_env_checker=True)

    caps = defaultdict(lambda: 1)
    for i, cap in enumerate(belief):
        caps[i] = cap
    game = pjag(env=env, capabilities=caps)

    return env, game

def get_ground_truth_rollout(type_dict: dict, env_name: str):
    # if the pre-computed plan exists then load it, otherwise get a new rollout and save it
    plan_file = PLAN_PATH + env_name + "-" + str(type_dict["type"]) +".npy"
    env, game = setup_envs(type_dict, env_name)
    if os.path.exists(plan_file):
        pf = np.load(plan_file, allow_pickle=True).item()
        obs = pf["trajectory"]
        plan = pf["plan"]
    else:
        obs, plan = rollout(game)
        pf = {"trajectory": obs, "plan": plan}
        np.save(plan_file, pf)

    return obs, plan, env

def rollout(game: pjag):
    # init game
    state = game.reset()
    done = False
    reward = 0

    puct_cfg = MCTSAgentConfig()
    puct_agent = MCTSAgent(puct_cfg, game)
    obs = []
    plan = []
    # run a trajectory
    while not done:
        action, info = puct_agent.step(game, state, reward, done, output_debug_info=True)
        state, reward, done, info = game.step(action)
        obs.append(state)
        plan.append(action)
    game.close()

    return obs, plan

def evaluate_methods(method_game: pjag, baseline_game: pjag, plan: list, gt_capabilities: list) -> dict:
    """ Evaluate the methods by running the plan on the method game and checking the legality of the actions."""

    baseline_agent = BaselineAgent(baseline_game) # all the baseline agent needs is the game's nametag to load the right policy

    agent = MCTSAgent(MCTSAgentConfig(), method_game)

    game_state = method_game.reset()
    bl_state = baseline_game.reset()
    reward = 0
    m_plan = []
    b_plan = []
    corrections = 0
    baseline_corrections = 0
    for action in plan:
        method_action, _ = agent.step(method_game, game_state, reward, False, output_debug_info=False) # to build the MCTS tree
        baseline_action = baseline_agent.step(bl_state) # to get the baseline action
        m_plan.append(method_action)
        b_plan.append(baseline_action)
        game_state, _, _, _ = method_game.step(action)
        bl_state, _, _, _ = baseline_game.step(action)

        if method_action != action:
            corrections += 1
        if baseline_action != action:
            baseline_corrections += 1
    
    num_illegal_method = check_plan_legality(m_plan, gt_capabilities)
    num_illegal_bl = check_plan_legality(b_plan, gt_capabilities)

    return {"m_illegal": num_illegal_method, "b_illegal": num_illegal_bl,
            "m_corrections": corrections, "b_corrections": baseline_corrections}

def check_plan_legality(plan: list, caps: list) -> int:
    """
    Check the legality of the plan given the capabilities.
    Returns the number of illegal actions in the plan.
    """
    illegal_actions = 0
    for action in plan:
        if action[1] == 10:
            continue
        if caps[action[1]] == 0:
            illegal_actions += 1
    return illegal_actions

def _save(data: dict):
        """
        Save the game state and images to a file.

        Returns:
        - fname: The name of the saved file, or None if saving was not successful.
        """
        fnames = os.listdir(EXP_PATH)
        fnames = [f for f in fnames if os.path.isfile(EXP_PATH + f)]
        # Find next available 4-digit folder name
        existing = [int(d) for d in fnames]
        next_id = max(existing) + 1 if existing else 0
        fname = f"{next_id:04d}"
        
        with open(EXP_PATH + fname, "w") as f:
            json.dump(data, f, indent=4)
        
        return fname

def baseline_plan(env: pjag):
    """ Runs one simulation of the game using the baseline agent and returns the trajectory if one is found.

    Returns:
        trajectory (list): A trajectory of states visited during the simulation, or None if no trajectory is found.
    """
    state = reset_env(env)
    done = False
    plan = []
    
    baseline_agent = BaselineAgent(env)
    
    while not done:
        action = baseline_agent.step(state)
        state, _, done, _ = step_env(env, action)
        plan.append(action)

    env.close()

    return plan if plan else None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run an experiment with the specified agent type.")
    # add flag to specify if we want cached or online
    parser.add_argument("--cached", action="store_true", help="Use cached learner instead of online learner.")
    parser.add_argument("--runs", type=int, default=1, help="Number of runs to perform for the experiment. Default is 1.")
    args = parser.parse_args()

    # Only consider the 2->3 changing capability scenario. Get 5 envs with one agent, and then all 9 with the other.

    with open(f"experiment_configs/type_2.json", "r") as f:
        type_dict_1 = json.load(f)

    with open(f"experiment_configs/type_3.json", "r") as f:
        type_dict_2 = json.load(f)
    
    for _ in range(args.runs):
        print(f"Run {_ + 1}/{args.runs}")
        print("----------------------------------------")

        if args.cached:
            learner = CachedLearner(capabilities=[0]*10, samples=500, threshold=0.03, kde=False, diverse=False, verbose=False, parallel=True)
        else:
            learner = Learner(dim=10, samples=500, threshold=0.03, kde=False, diverse=False, verbose=False, parallel=True)

        # check what envs are available and what policies are available
        avail_envs = [env.split('.')[0] for env in os.listdir("generated_levels")]

        avail_policies = [pol.split('.')[0] for pol in os.listdir("precompute/exp_policies")]
        
        envs = [env for env in avail_envs if env in avail_policies]

        data = {}
        data["gt_capabilities_1"] = type_dict_1["gt_capabilities"]
        data["gt_capabilities_2"] = type_dict_2["gt_capabilities"]
        ml_capabilities = []
        corrections = []
        baseline_corrections = []
        illegal_actions = []
        baseline_illegal_actions = []
        # select 5 random envs
        sampled_envs = random.sample(envs, min(5, len(envs)))
        print(f"Selected environments for the experiment: {sampled_envs}")

        for env_name in sampled_envs:
            print(f"Running experiment for environment: {env_name}")
            obs, plan, env = get_ground_truth_rollout(type_dict_1, env_name)
            print("GT Plan: ", plan)

            method_env, method_game = setup_belief_game(learner.best_params if learner.best_params else [1,1,1,1,1,1,1,1,1,1], env_name)

            bl_env, bl_game = setup_belief_game([1,1,1,1,1,1,1,1,1,1], env_name)

            evals = evaluate_methods(method_game, bl_game, plan, type_dict_1["gt_capabilities"])
            corrections.append(evals["m_corrections"])
            baseline_corrections.append(evals["b_corrections"])
            illegal_actions.append(evals["m_illegal"])
            baseline_illegal_actions.append(evals["b_illegal"])

            print("Game finished, starting learning phase")
            st = time.time()
            learner.learn(env, obs) if not args.cached else learner.learn(env.nametag, obs)
            et = time.time()
            print(f"Learning phase finished in {et - st} seconds for {learner.sample_bank} samples")
            print("Possible constraints found: ", len(learner.possible_constraints))
            print("Best parameters: ", learner.best_params)
            print("Learner updates: ", learner.learner_updates)
            print("Possible constraints: ", len(learner.possible_constraints))
            ml_capabilities.append(learner.best_params) if learner.best_params else ml_capabilities.append([1,1,1,1,1,1,1,1,1,1])
        
        data["ml_capabilities_1"] = ml_capabilities
        data["sampled_envs_1"] = sampled_envs
        data["corrections_1"] = corrections
        data["baseline_corrections_1"] = baseline_corrections
        data["illegal_actions_1"] = illegal_actions
        data["baseline_illegal_actions_1"] = baseline_illegal_actions

        print("Changing capabilities")
        envs = [env for env in avail_envs if env in avail_policies]
        random.shuffle(envs)

        ml_capabilities = []
        corrections = []
        baseline_corrections = []
        illegal_actions = []
        baseline_illegal_actions = []
        for env_name in envs:
            print(f"Running experiment for environment: {env_name}")
            obs, plan, env = get_ground_truth_rollout(type_dict_2, env_name)
            print("GT Plan: ", plan)

            method_env, method_game = setup_belief_game(learner.best_params if learner.best_params else [1,1,1,1,1,1,1,1,1,1], env_name)

            bl_env, bl_game = setup_belief_game([1,1,1,1,1,1,1,1,1,1], env_name)

            evals = evaluate_methods(method_game, bl_game, plan, type_dict_2["gt_capabilities"])
            corrections.append(evals["m_corrections"])
            baseline_corrections.append(evals["b_corrections"])
            illegal_actions.append(evals["m_illegal"])
            baseline_illegal_actions.append(evals["b_illegal"])

            print("Game finished, starting learning phase")
            st = time.time()
            learner.learn(env, obs) if not args.cached else learner.learn(env.nametag, obs)
            et = time.time()
            print(f"Learning phase finished in {et - st} seconds for {learner.sample_bank} samples")
            print("Possible constraints found: ", len(learner.possible_constraints))
            print("Best parameters: ", learner.best_params)
            print("Learner updates: ", learner.learner_updates)
            print("Possible constraints: ", len(learner.possible_constraints))
            ml_capabilities.append(learner.best_params) if learner.best_params else ml_capabilities.append([1,1,1,1,1,1,1,1,1,1])

        data["ml_capabilities_2"] = ml_capabilities
        data["sampled_envs_2"] = sampled_envs
        data["corrections_2"] = corrections
        data["baseline_corrections_2"] = baseline_corrections
        data["illegal_actions_2"] = illegal_actions
        data["baseline_illegal_actions_2"] = baseline_illegal_actions

        _save(data)
        print(f"Run {_ + 1} finished, results saved.")
