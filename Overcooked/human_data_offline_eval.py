import numpy as np
from method.method import CachedLearner
from scipy.spatial.distance import hamming
import os

GT_PARAMS = {1: [1, 0, 0, 1, 1, 1, 1, 1, 0, 1],
             2: [1, 0, 0, 0, 1, 1, 1, 1, 1, 1],
             3: [1, 1, 1, 1, 0, 0, 1, 1, 0, 1]}

def run_eval(diversity: float):

    dset = np.load("macro_trajectories/human_macro_trajectory_dataset.npy", allow_pickle=True).item()
    baseline_eval_tensor = np.zeros((15,5,3))
    baseline_posterior_size_tensor = np.zeros((15,5,3))
    diverse_eval_tensor = np.zeros((15,5,3))
    diverse_posterior_size_tensor = np.zeros((15,5,3))

    for exp, trajs in dset.items():
        l = CachedLearner(capabilities=[0]*10, samples=500, threshold=0.03, diverse=False, verbose=False, parallel=True)
        dl = CachedLearner(capabilities=[0]*10, samples=500, threshold=0.03, diverse=True, diversity=diversity, verbose=False, parallel=True)
        a = exp[0] - 1
        b = exp[1] - 1

        for i, task in enumerate(exp[2]):
            l.learn(task, trajs[i])
            dl.learn(task, trajs[i])
            ml_params = l.best_params
            if not ml_params:
                baseline_eval_tensor[a, i, b] = 1.0
            else:
                baseline_eval_tensor[a, i, b] = hamming(GT_PARAMS[exp[1]], ml_params)

            ml_params = dl.best_params
            if not ml_params:
                diverse_eval_tensor[a, i, b] = 1.0
            else:
                diverse_eval_tensor[a, i, b] = hamming(GT_PARAMS[exp[1]], ml_params)
            diverse_posterior_size_tensor[a, i, b] = len(dl.possible_constraints)
            baseline_posterior_size_tensor[a, i, b] = len(l.possible_constraints)

    # compute stats from the evaluation tensor
    baseline_eval_mean = np.mean(baseline_eval_tensor, axis=0)    
    baseline_eval_std = np.std(baseline_eval_tensor, axis=0)
    baseline_eval_ci = 1.96 * baseline_eval_std / np.sqrt(baseline_eval_tensor.shape[0])
    baseline_posterior_mean = np.mean(baseline_posterior_size_tensor, axis=0)
    baseline_posterior_std = np.std(baseline_posterior_size_tensor, axis=0)
    baseline_posterior_ci = 1.96 * baseline_posterior_std / np.sqrt(baseline_posterior_size_tensor.shape[0])

    print("Evaluation Mean:", baseline_eval_mean)
    print("Evaluation Std:", baseline_eval_std)
    print("Posterior Mean:", baseline_posterior_mean)
    print("Posterior Std:", baseline_posterior_std)

    # Run evaluation for diverse case
    diverse_eval_mean = np.mean(diverse_eval_tensor, axis=0)
    diverse_eval_std = np.std(diverse_eval_tensor, axis=0)
    diverse_eval_ci = 1.96 * diverse_eval_std / np.sqrt(diverse_eval_tensor.shape[0])
    diverse_posterior_mean = np.mean(diverse_posterior_size_tensor, axis=0)
    diverse_posterior_std = np.std(diverse_posterior_size_tensor, axis=0)
    diverse_posterior_ci = 1.96 * diverse_posterior_std / np.sqrt(diverse_posterior_size_tensor.shape[0])

    print("Diverse Evaluation Mean:", diverse_eval_mean)
    print("Diverse Evaluation Std:", diverse_eval_std)
    print("Diverse Posterior Mean:", diverse_posterior_mean)
    print("Diverse Posterior Std:", diverse_posterior_std)

    # save this to npz
    os.makedirs("human_experiment_results", exist_ok=True)
    np.savez(f"human_experiment_results/eval_{diversity}.npz",
             baseline_eval_mean=baseline_eval_mean,
             baseline_eval_std=baseline_eval_std,
             baseline_eval_ci=baseline_eval_ci,
             baseline_posterior_mean=baseline_posterior_mean,
             baseline_posterior_std=baseline_posterior_std,
             baseline_posterior_ci=baseline_posterior_ci,
             diverse_eval_mean=diverse_eval_mean,
             diverse_eval_std=diverse_eval_std,
             diverse_eval_ci=diverse_eval_ci,
             diverse_posterior_mean=diverse_posterior_mean,
             diverse_posterior_std=diverse_posterior_std,
             diverse_posterior_ci=diverse_posterior_ci)


if __name__ == "__main__":
    for d in [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]:
        run_eval(diversity=d)
