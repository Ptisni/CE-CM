import argparse
import os
from pathos.multiprocessing import ProcessingPool
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from method.simulation import Simulation, DiverseSimulation
import numpy as np
import gymnasium as gym
import gym_macro_overcooked # needs to be imported in order to register the environments
from precompute.q_table import QTable # needs to be imported for unpickling to work
from collections import defaultdict
from itertools import product

def get_rollout(sample, env):
    sim = Simulation(env, capabilities=sample)
    trace = sim.simulate()
    
    del sim
    if trace is None:
        return (sample, None)
    trace_npy = np.array(trace).flatten()
    return (sample, trace_npy)

def get_diverse_rollout(sample, env, diversity):
    sim = DiverseSimulation(env, capabilities=sample)
    traces = sim.simulate(diversity)
    del sim
    if not traces:
        return (sample, None)
    # Flatten the traces and convert to numpy array
    traces_npy = [np.array(trace).flatten() for trace in traces]
    return (sample, traces_npy)

def get_samples(num_samples, dim, resample=False, n_resample=3):
    # get all possible combinations of binary vectors of length dim with 0s and 1s
    binary_vecs = list(product([0, 1], repeat=dim))

    # sample down to num_samples
    if len(binary_vecs) > num_samples:
        np.random.seed(42)
        idxs = np.random.choice(len(binary_vecs), num_samples, replace=False)
        binary_vecs = np.array([binary_vecs[i] for i in idxs])
    
    if resample:
        binary_vecs = np.vstack((binary_vecs, *[binary_vecs]*n_resample))
    
    return np.array(binary_vecs).tolist()

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Precompute rollouts for a given environment and number of samples.")
    parser.add_argument("--env", type=str, required=True, help="Environment name to precompute rollouts for.")
    parser.add_argument("--num_samples", type=int, default=500, help="Number of rollouts to generate.")
    parser.add_argument("--dim", type=int, default=10, help="Dimension of the samples.")
    parser.add_argument("--resample", action="store_true", help="Whether to resample the rollouts if they already exist.")
    parser.add_argument("--diverse", action="store_true", help="Whether to use diverse simulation instead of single trajectory simulation.")
    parser.add_argument("--diversity", type=float, default=0.35, help="Diversity parameter for diverse simulation. Only needed if --diverse is set.")

    args = parser.parse_args()

    # check if the path directory exists for this environment, and if not create it
    PATH = os.getcwd() + "/precompute/"
    if args.diverse:
        path = PATH + f"diverse_rollouts/{args.env}_{args.diversity}.npy"
    else:
        path = PATH + f"rollouts/{args.env}.npy"
    
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    else:
        print(f"Rollouts for {args.env} already exist at {path}. Overwriting.")
        os.remove(path)

    # Define environment parameters
    
   
    rewardDict = {"chopped": 0.5, "correct delivery": 1, "wrong delivery": -1, "step penalty": -0.1}
    
   
    env_params = {
        'rewardDict': rewardDict,
        'map_file': f'{args.env}.txt',  # Specify the map file
        'debug': False,
        'max_steps': 20,
        'restricted_actions': defaultdict(lambda: 0)
    }

    env = gym.make('Overcooked-Macro-Actions-v0', **env_params, disable_env_checker=True)
    s = get_samples(args.num_samples, args.dim, resample=args.resample)
    
    envs = [env for _ in range(args.num_samples)]
    samples = [sample for sample in s]
    divs = [args.diversity for _ in range(args.num_samples)] if args.diverse else None

    print(f"Generating {len(samples)} rollouts for environment {args.env} with dimension {args.dim}.")
    
    p = ProcessingPool()

    if args.diverse:
        results = list(p.map(get_diverse_rollout, samples, envs, divs))
    else:
        results = list(p.map(get_rollout, samples, envs))

    results_dict = {tuple(r[0]):r[1] for r in results if r[1] is not None}
    print(f"Saving rollouts to {path}.")
    np.save(path, results_dict)
