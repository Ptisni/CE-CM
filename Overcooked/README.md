# Estimating Capabilities in Overcooked

This repository contains the experiment code for capability inference and
planning in the macro-action Overcooked environment used in the associated
journal paper titled Partner Capability Estimation for Task-Agnostic Adaptation in Ad-Hoc Teamwork by Peter Tisnikar et al.

All commands listed below should be run from the repository root.

## Repository Layout

- `agent_experiment.py`: agent capability inference experiment, with partners controlled by MCTS.
- `changing_capabilities_experiment.py`: changing capability inference experiment.
- `human_experiment.py`: human data collection script that spins up a playable interface.
- `human_data_offline_eval.py`: offline evaluation over saved human trajectories.
- `method/`: inference code, including online and cached learners.
- `planners/`: baseline, MCTS, and diverse plan extraction code.
- `precompute/`: Q-table training and rollout/tree cache computation scripts.
- `human_study/`: Pygame interface used by the human experiment.
- `experiment_configs/`: capability types used in our experiments.
- `generated_levels/`: levels used by the paper experiment scripts.
- `tests/`: unit tests.

## Dependencies and Setup

Dependencies are managed by [uv](https://docs.astral.sh/uv/).

The main external dependency of this repository is the macro [Overcooked](https://github.com/Ptisni/gym-macro-overcooked) environment that lives in a separate repository`uv` installs the environment from the `paper-release` tag from the `stable` branch.

After cloning this repository, simply install dependencies with `uv`:

```bash
uv sync
```

### Editable Environment Checkout

If you wish to change the environment and prefer to work locally, create a sibling editable checkout and overlay it
into the local virtual environment by using this bash script:

```bash
./setup_editable_overcooked_env.sh
```

That script clones or updates `../gym-macro-overcooked` at the
`stable` branch, runs `uv sync`, and installs the sibling checkout in editable
mode. Re-run the script after `uv sync` if you want to keep using the editable
override.

## Caching and Precomputed Data

Cached runs are optional, but the paper experiments were designed around
precomputed Q-tables and rollout caches to speed up computation and aid reproducibility.

Expected cache locations:

- `precompute/exp_policies/*.npy`: Q-table policies used by MCTS planner and baseline agent.
- `precompute/rollouts/*.npy`: cached single-rollout inference samples.
- `precompute/diverse_rollouts/*.npy`: cached diverse-rollout samples.
- `precompute/trees/*.npy`: cached transition trees (debug).

The above caches are hosted at:

https://huggingface.co/datasets/Ptisni/cecm_precompute

Install it with:

```bash
./download_precomputed_data.sh
```

The script downloads the ZIP artifact from Hugging Face and extracts it into
`precompute/`. It refuses to merge into a non-empty target unless `--overwrite`
is supplied.

Alternatively, you can generate caches locally by running the following scripts:
```bash
./get_rollouts.sh
./get_diverse_rollouts.sh
./get_trees.sh
```
Train a Q-table policy for a level:

```bash
uv run python precompute/q_table.py --map-file level1-lot.txt --total-timesteps 100000 --q-default 0.01
```
If a cached run is requested before the required cache exists, the code raises
a cache-specific `FileNotFoundError` explaining which precompute step is needed.

## Human Data

The human data inference script expects `macro_trajectories/` to contain
`human_macro_trajectory_dataset.npy` and the per-trajectory folders used by the
diversity plots. The released human-trajectory artifact is hosted at:

https://huggingface.co/datasets/Ptisni/overcooked_macro_trajectories

Install it with:

```bash
./download_trajectories.sh
```

We recommend downloading or generating the caches before running the human data analysis.

## Running Experiments

Agent experiment:

```bash
uv run python agent_experiment.py --type 1 --cached --runs 1
```

Changing-capabilities experiment:

```bash
uv run python changing_capabilities_experiment.py --cached --runs 1
```

Human experiment:

```bash
uv run python human_experiment.py
```

Offline human-data evaluation:

```bash
uv run python human_data_offline_eval.py
```

To then reproduce the results, you can run the ``plotting.ipynb`` and ``plotting_diverse.ipynb`` notebooks to generate all plots that you can find in the original paper.

## Tests

Run the release tests with:

```bash
uv run pytest -q
```
