from copy import deepcopy
import gymnasium as gym
import gym_macro_overcooked # needs to be imported in order to register the environments
from human_study.overcooked_interface import OvercookedMacroInterfaceBaseline
from collections import defaultdict
from method.method import CachedLearner
from precompute.q_table import QTable # for some reason this is needed for pickling to work correctly
import json
import os
import numpy as np

#               0          1              2             3            4               5              6                7             8          9      10                11      12     13      14
actionName = ["stay", "get tomato", "get lettuce", "get onion", "get plate 1", "get plate 2", "go to knife 1", "go to knife 2", "deliver", "chop", "go to counter", "right", "down", "left", "up"]
# this is only here for printing purposes, if we want to remove it it needs to be somewhere else
ACTIONS = ["tomato", "lettuce", "onion", "plate",
    "deliver", "chop"]

EXP_PATH = "human_experiment_results/"

def setup_env(type_dict: dict, env_name: str):
    env_params = {
                    'rewardDict': type_dict["rewardDict"],
                    'map_file': env_name + '.txt',
                    'debug': False,
                    'restricted_actions': defaultdict(lambda: 0),  # no restrictions
                    'max_steps': 20,
                }
    
    env_params["restricted_actions"].update({a:1 for a in type_dict["restricted_actions"]})
    print(f"Restricted actions: {env_params['restricted_actions']}")
    env = gym.make('Overcooked-Macro-Actions-v0', **env_params, disable_env_checker=True)

    return env

def get_rollout(type_dict: dict, env_name: str, save=False):
    env = setup_env(type_dict, env_name)

    interface = OvercookedMacroInterfaceBaseline(env, save=save)
    done = False
    trajectory = []
    try:
        while not done:
            # Step and render the environment
            obs, rewards, done, info = interface.loop()
            trajectory.append(obs)
        st_trajectory = deepcopy(interface.state_traj)
    finally:
        interface.close()  # Ensure the environment is closed properly
    return trajectory, st_trajectory, interface.planner_env

def calculate_params(possible_constraints) -> list:
        "Do simple counts among the possible constraints"
        counts = np.sum(possible_constraints, axis=0)/len(possible_constraints)
        print("Counts: ", counts)
        # binarize the coounts
        binarized_counts = [1 if count > 0.5 else 0 for count in counts]
        return binarized_counts

def _save(data: dict):
        """
        Save the game state and images to a file.

        Returns:
        - fname: The name of the saved file, or None if saving was not successful.
        """
        if not os.path.exists(EXP_PATH):
            os.makedirs(EXP_PATH)
        fnames = os.listdir(EXP_PATH)
        fnames = [f for f in fnames if os.path.isfile(EXP_PATH + f)]
        # Find next available 4-digit folder name
        existing = [int(d) for d in fnames]
        next_id = max(existing) + 1 if existing else 0
        fname = f"{next_id:04d}"
        
        with open(EXP_PATH + fname, "w") as f:
            json.dump(data, f, indent=4)
        
        return fname

if __name__ == "__main__":

    type_order = np.random.choice([1, 2, 3], size=3, replace=False)

    results = {int(i): {} for i in type_order}

    for t in type_order:
        with open(f"experiment_configs/type_{t}.json", "r") as f:
            type_dict = json.load(f)

        [print("\n") for _ in range(5)]  # just to make it more readable
        print(f"Running experiment with type {t} and capabilities: {type_dict['capabilities']}")
        input("Press Enter to continue when you are ready!")
    
        learner = CachedLearner(capabilities=[0]*10, samples=500, threshold=0.03, diverse=False, verbose=False, parallel=True)
        diverse_learner = CachedLearner(capabilities=[0]*10, samples=500, threshold=0.03, diverse=True, verbose=False, parallel=True)
            
        best_params = defaultdict(lambda: 1)
        diverse_best_params = defaultdict(lambda: 1)

        avail_envs = [env.split('.')[0] for env in os.listdir("generated_levels")]
        avail_policies = [pol.split('.')[0] for pol in os.listdir("precompute/exp_policies")]
        
        envs = [env for env in avail_envs if env in avail_policies]
        sampled_envs = list(np.random.choice(envs, min(5, len(envs)), replace=False))

        print(f"Selected environments for the experiment: {sampled_envs}")

        l_params = []
        dl_params = []
        
        l_numsamples = []
        dl_numsamples = []
        
        for env_name in sampled_envs:
            obs, tree_obs, env = get_rollout(type_dict, env_name, save=True)
            print("Game finished, starting learning phase")
            
            learner.learn(env.nametag, obs)
        
            diverse_learner.learn(env.nametag, obs)
            
            best_params.update({i:v for i, v in enumerate(learner.best_params)}) if learner.best_params else best_params
            diverse_best_params.update({i:v for i, v in enumerate(diverse_learner.best_params)}) if diverse_learner.best_params else diverse_best_params
            print("Current best parameters:", learner.best_params)
            print("Current diverse best parameters:", diverse_learner.best_params)
            l_params.append(learner.best_params)
            dl_params.append(diverse_learner.best_params)
            l_numsamples.append(len(learner.possible_constraints))
            dl_numsamples.append(len(diverse_learner.possible_constraints))
            
        results[int(t)]["learner_params"] = l_params
        results[int(t)]["diverse_learner_params"] = dl_params
        results[int(t)]["learner_numsamples"] = l_numsamples
        results[int(t)]["diverse_learner_numsamples"] = dl_numsamples
        results[int(t)]["envs"] = sampled_envs
        results[int(t)]["updates"] = learner.learner_updates
        results[int(t)]["diverse_updates"] = diverse_learner.learner_updates

    fname = _save(results)
    print(f"Results saved to {EXP_PATH + fname}")
    print("Experiment completed!")
