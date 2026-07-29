import argparse
import os
from pathos.multiprocessing import ProcessingPool
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from planners.generate_tree import generate_tree
import numpy as np
import gymnasium as gym
import gym_macro_overcooked # needs to be imported in order to register the environments
from collections import defaultdict
from itertools import product
from planners.game import ParameterizedJointActionGame as pjag

def get_samples(num_samples, dim):
    # get all possible combinations of binary vectors of length dim with 0s and 1s
    binary_vecs = list(product([0, 1], repeat=dim))

    # sample down to num_samples
    if len(binary_vecs) > num_samples:
        np.random.seed(42)
        idxs = np.random.choice(len(binary_vecs), num_samples, replace=False)
        binary_vecs = np.array([binary_vecs[i] for i in idxs])
    
    return np.array(binary_vecs).tolist()

def get_tree(sample, env, depth):
    """
    Generate a tree for the given sample and environment.
    
    Args:
        sample (list): The capabilities sample.
        env (pjag): The environment instance.
        depth (int): The maximum depth of the tree.
    
    Returns:
        dict: The generated state transition tree.
    """
    # load capabilities into a defaultdict
    caps = defaultdict(lambda: 0, {i: v for i, v in enumerate(sample)})
    env = pjag(caps, env)
    root = generate_tree(env, depth)

    return sample, root

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Precompute trees for a given environment and number of samples, and tree depth.")
    parser.add_argument("--env", type=str, required=True, help="Environment name to precompute trees for.")
    parser.add_argument("--num_samples", type=int, default=500, help="Number of trees to generate.")
    parser.add_argument("--dim", type=int, default=10, help="Dimension of the samples.")
    parser.add_argument("--depth", type=int, default=2, help="Maximum depth of the tree.")
    args = parser.parse_args()

    # check if the path directory exists for this environment, and if not create it
    PATH = os.getcwd() + "/precompute/"
    path = PATH + f"trees/{args.env}.npy"
    
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    else:
        print(f"Trees for {args.env} already exist at {path}. Overwriting.")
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
    s = get_samples(args.num_samples, args.dim)
    
    envs = [env for _ in range(args.num_samples)]
    samples = [sample for sample in s]
    depth = [args.depth for _ in range(args.num_samples)]

    print(f"Generating {len(samples)} trees for environment {args.env} with dimension {args.dim}.")

    p = ProcessingPool()

    results = list(p.map(get_tree, samples, envs, depth))

    results_dict = {tuple(r[0]):r[1] for r in results if r[1] is not None}
    print(f"Saving trees to {path}.")
    np.save(path, results_dict)
