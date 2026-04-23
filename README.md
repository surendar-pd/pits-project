# Multi-Agent Traffic Signal Control

SUMO-based course project for cooperative traffic signal control on a 4x4 grid network. The project is inspired by the MATLIT paper, but it is not a full reproduction of MATLIT. Instead, it implements a practical benchmark suite with classical controllers and shared-policy reinforcement learning controllers.

## Scope

- Traffic scenario: ordinary urban traffic, no priority/emergency vehicle logic.
- Network: `sumo-rl` RESCO `grid4x4` scenario.
- Simulation horizon: 600 seconds per evaluation episode.
- Final robustness evaluation: seeds `42`, `43`, `44`, `45`, and `46`.
- Classical baselines: Fixed-Time, Random, MaxPressure.
- RL methods: Shared DQN and Shared Double DQN.

Exploratory PPO/A2C scripts are present in `src/agents/`, but the final reported comparison should use Shared DQN and Shared Double DQN. The current PPO/A2C variants were unstable and are not part of the final result table.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
source scripts/activate_sumo_env.sh
```

Verify the environment:

```bash
source .venv/bin/activate
source scripts/activate_sumo_env.sh
python scripts/check_setup.py
```

`scripts/activate_sumo_env.sh` sets `SUMO_HOME` to the SUMO package installed inside the virtual environment.

## Project Structure

- `src/envs/`: SUMO environment factories and wrappers.
- `src/baselines/`: Fixed-Time, Random, and MaxPressure policies.
- `src/agents/`: RL training/evaluation entry points.
- `src/utils/`: CSV logging and plotting helpers.
- `experiments/`: experiment runners, aggregators, and plotting entry points.
- `results/`: generated models, logs, aggregate CSVs, and plots.

## Reproducing the Final Experiments

Activate the environment first:

```bash
source .venv/bin/activate
source scripts/activate_sumo_env.sh
```

Run the classical baselines over five seeds:

```bash
python experiments/run_baseline_seeds.py \
  --seeds 42 43 44 45 46 \
  --policies fixed_time random max_pressure \
  --episodes 1 \
  --num-seconds 600

python experiments/aggregate_baseline_seeds.py
```

Run Shared DQN. The final result uses 200 training episodes per seed:

```bash
python experiments/run_shared_dqn_seeds.py \
  --seeds 42 43 44 45 46 \
  --episodes 200 \
  --num-seconds 600

python experiments/aggregate_shared_dqn_seeds.py
```

Run Shared Double DQN. The current comparison uses 100 training episodes per seed:

```bash
python experiments/run_shared_double_dqn_seeds.py \
  --seeds 42 43 44 45 46 \
  --episodes 100 \
  --num-seconds 600

python experiments/aggregate_shared_double_dqn_seeds.py
```

Build the final fair comparison table and plots:

```bash
python experiments/aggregate_fair_results.py
python experiments/plot_results.py
```

## Final Results

Current fair seed-averaged comparison from `results/multiseed/comparison/fair_comparison_summary.csv`:

| Method | Mean Waiting Time (s) | Total Waiting Time (s) | Stopped Vehicles | Mean Speed |
|---|---:|---:|---:|---:|
| Fixed-Time | 199.40 +/- 1.66 | 19620.20 +/- 88.84 | 76.80 +/- 2.17 | 2.69 +/- 0.27 |
| Random | 6.22 +/- 0.23 | 322.20 +/- 11.17 | 13.00 +/- 1.41 | 8.34 +/- 0.37 |
| MaxPressure | 0.50 +/- 0.39 | 19.80 +/- 15.27 | 4.00 +/- 2.55 | 9.84 +/- 1.12 |
| Shared DQN | 2.72 +/- 5.42 | 126.20 +/- 255.39 | 4.40 +/- 2.07 | 10.10 +/- 0.73 |
| Shared Double DQN | 0.87 +/- 0.08 | 34.80 +/- 3.42 | 6.80 +/- 1.79 | 8.87 +/- 0.70 |

Key takeaways:

- MaxPressure is the best overall controller in the five-seed robustness evaluation.
- Shared DQN is strong on most seeds but unstable overall because one seed collapses badly and drives up the variance.
- Shared Double DQN provides a more stable second RL comparison, but it still does not beat MaxPressure.
- Fixed-Time and Random are much worse than MaxPressure and the learned controllers.
- The main project conclusion is now robustness-oriented: learned methods can be competitive, but stability matters as much as best-case performance.

## Generated Artifacts

Important CSVs:

- `results/multiseed/baselines/baseline_seed_runs.csv`
- `results/multiseed/baselines/baseline_seed_summary.csv`
- `results/multiseed/shared_dqn/shared_dqn_seed_runs.csv`
- `results/multiseed/shared_dqn/shared_dqn_seed_summary.csv`
- `results/multiseed/shared_double_dqn/shared_double_dqn_seed_runs.csv`
- `results/multiseed/shared_double_dqn/shared_double_dqn_seed_summary.csv`
- `results/multiseed/comparison/fair_comparison_summary.csv`

Important plots:

- `results/plots/fair_comparison_mean_waiting_time.png`
- `results/plots/fair_comparison_total_waiting_time.png`
- `results/plots/fair_comparison_total_stopped.png`
- `results/plots/shared_dqn_mean_reward_curve.png`
- `results/plots/dqn_vs_maxpressure_waiting_time_over_time.png`

Report helper:

- `report/RESULTS_SUMMARY.md`
- `report/figures/PROJECT_PIPELINE_DIAGRAM.md`

## Submission Notes

The repository is small enough to submit with the final CSVs, plots, and trained multi-seed models. The `.gitignore` excludes the virtual environment, Python cache files, exploratory smoke-test logs, and older single-run model outputs.

Before final submission, verify:

```bash
source .venv/bin/activate
source scripts/activate_sumo_env.sh
python experiments/aggregate_fair_results.py
python experiments/plot_results.py
```

## Notes

- SUMO/TraCI sometimes prints transient retry or connection-refused messages at startup. If the episode finishes and CSV files are written, the run is valid.
- The shell message `command not found: compdef` is a local shell configuration issue and unrelated to the project.
- Longer training improved Shared DQN relative to the early 100-episode runs, but the five-seed robustness test revealed a failure case on seed `46`. That instability should be discussed honestly in the final report rather than excluded.
