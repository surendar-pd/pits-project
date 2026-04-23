# Results Summary

This file summarizes the final experiment set for the project report. Full reproduction commands are listed in `README.md`.

## Final Methods

Classical baselines:

- Fixed-Time
- Random
- MaxPressure

Reinforcement learning methods:

- Shared DQN
- Shared Double DQN

Exploratory methods not used in the final table:

- Centralized PPO
- Shared A2C
- Shared PPO

These exploratory methods either collapsed or performed worse than the usable baselines in smoke tests, so they should be discussed only as implementation attempts or limitations if needed.

## Final Fair Comparison

Final robustness evaluation uses seeds `42`, `43`, `44`, `45`, and `46`, with 600 seconds per evaluation episode.

| Method | Mean Waiting Time (s) | Total Waiting Time (s) | Stopped Vehicles | Mean Speed |
|---|---:|---:|---:|---:|
| Fixed-Time | 199.40 +/- 1.66 | 19620.20 +/- 88.84 | 76.80 +/- 2.17 | 2.69 +/- 0.27 |
| Random | 6.22 +/- 0.23 | 322.20 +/- 11.17 | 13.00 +/- 1.41 | 8.34 +/- 0.37 |
| MaxPressure | 0.50 +/- 0.39 | 19.80 +/- 15.27 | 4.00 +/- 2.55 | 9.84 +/- 1.12 |
| Shared DQN | 2.72 +/- 5.42 | 126.20 +/- 255.39 | 4.40 +/- 2.07 | 10.10 +/- 0.73 |
| Shared Double DQN | 0.87 +/- 0.08 | 34.80 +/- 3.42 | 6.80 +/- 1.79 | 8.87 +/- 0.70 |

Source CSV:

- `results/multiseed/comparison/fair_comparison_summary.csv`

## Interpretation

MaxPressure is the strongest overall controller in the five-seed evaluation. It remains far better than Fixed-Time and Random, and it also outperforms both RL methods on the waiting-time metrics when robustness is taken into account.

Shared DQN is still interesting because it performs very well on four seeds, but it is not stable enough to claim as the best learned controller overall. The seed `46` collapse causes very large variance and substantially worsens its mean waiting-time result.

Shared Double DQN is more stable than Shared DQN in this five-seed check, but it still does not outperform MaxPressure. It remains useful as the second RL comparison in the report.

## Figures To Use

Recommended report figures:

- `results/plots/fair_comparison_mean_waiting_time.png`
- `results/plots/fair_comparison_total_waiting_time.png`
- `results/plots/fair_comparison_total_stopped.png`
- `results/plots/shared_dqn_mean_reward_curve.png`
- `results/plots/dqn_vs_maxpressure_waiting_time_over_time.png`
- `report/figures/PROJECT_PIPELINE_DIAGRAM.md` (render this into the report as the pipeline figure)

Use the fair comparison plots for final evaluation because they include seed-averaged mean/std results.

## Suggested Report Structure

1. Introduction
2. Related Work and Motivation
3. Environment and Task Setup
4. Methods
5. Experimental Setup
6. Results and Discussion
7. Limitations
8. Conclusion

## Important Limitations

- This project is inspired by MATLIT but does not reproduce MATLIT, TSAC, MASAC, MAT, or CoLight.
- The experiment uses one 4x4 RESCO grid scenario and five seeds.
- Shared DQN shows instability across seeds, so best-case performance and robust performance differ.
- Demand pattern comes from the SUMO-RL RESCO scenario rather than a custom generated traffic distribution.
- The current actor-critic/PPO variants were exploratory and unstable.
- MaxPressure remains a very strong hand-crafted baseline, so learned-method improvements should be discussed carefully and not overstated.
