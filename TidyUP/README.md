# TidyUP Experiments

This repository contains CECM experiments for learning human
capabilities in collaborative planning domains. It uses PDDL domains/problems,
the POPF planner, and a local version of OTPL for PDDL parsing and
simulation support.

## Requirements

- Python 3.11.
- UV for dependency/environment management.
- Linux for the bundled POPF executable. POPF will not run on any other platform, and you will have to replace it by your own planner executable.

The current Python runtime dependencies are:

- `antlr4-python3-runtime==4.10`
- `matplotlib`
- `numpy`
- `scipy`
- `pathos`
- `scienceplots`
- `typing_extensions`

`pytest` is needed for tests.

## Planner Compatibility

The repository currently includes a bundled `popf` executable. It is a 32-bit
Linux binary, so it is expected to fail on macOS and on platforms that cannot
execute 32-bit Linux binaries.

On Linux, the bundled planner may work directly:

```bash
./popf -n domains/cleanup_domain_joint_action.pddl domains/cleanup_problem_joint_action_empty.pddl
```

On macOS, Windows, or incompatible Linux systems, install or build a compatible
POPF planner separately and point the experiment runner at it:

```bash
uv run python main.py --planner_path /path/to/popf
```

You can also set the `POPF_PATH` environment variable before running scripts.

## Running Experiments

The main entry point is `main.py`.

```bash
uv python install 3.11
uv sync
uv run python main.py --human_config only_wash_dense.json --n_problems 5
```

Important options:

- `--human_config`: name of a JSON config in `configs/`.
- `--n_problems`: number of sampled planning problems to run.
- `--samples`: number of samples used by the learning method.
- `--threshold`: acceptance threshold for the learning method.
- `--planner_path`: path to a POPF executable to use instead of `./popf`.
- `--replanning`: whether to replan after repeated disagreements.
- `--r_cecm`: whether replanning should also update CE-CM beliefs.
- `--no-parallel`: disable parallel CE-CM sampling.
- `--no-save`: skip writing result JSON.

Saved experiment JSON is written to `results/`; the directory is created
automatically if needed. `plotter.ipynb` writes figures to `plots/` and also
creates that directory automatically.

New result files use the `cecm_beliefs` key for learned belief traces.

## Code Layout

Reusable Python code lives in the `cecm/` package:

- `cecm/learner.py`: `Learner` and `BernoulliLearner`.
- `cecm/agents.py`: planner-backed agent classes.
- `cecm/environment.py`: experiment environments.
- `cecm/simulation.py`: trace simulation over grounded PDDL states.
- `cecm/pddl_editor.py`: problem editing helpers.
- `cecm/metrics.py`: result metrics used by experiments.
- `cecm/planning.py`: POPF output parsing.

Repository-level scripts, configs, domains, the bundled planner, and notebook
artifacts remain at the repository root.

## Configs And Domains

Experiment configs live in `configs/`. Each config points to domain and problem
files in `domains/` and lists the human capabilities to expose.

Example:

```json
{
  "domain_file": "cleanup_domain_joint_action.pddl",
  "problem_file": "cleanup_problem_joint_action_empty.pddl",
  "human_actions": [
    "global_move",
    "pick_bathroom",
    "global_wash",
    "place_bathroom"
  ]
}
```


## OTPL

`otpl/` is a local fork of Open Task Planning Library. This repository
depends on local changes in that fork, and upstream OTPL is no longer actively
maintained.

The copy has been unlinked from its upstream Git repository and pruned
to the PDDL runtime subset used by this project. OTPL's BSD license notice is
preserved in `otpl/LICENSE`.

## Tests

Current tests live in `tests/`. Run them with:

```bash
uv run pytest
```

Tests that require POPF are skipped when the planner is unavailable or cannot
find a plan.
