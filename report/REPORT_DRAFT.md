# Shared-Policy Reinforcement Learning for Urban Traffic Signal Control

Prepared for: `[Course / Professor Name]`  
Prepared by: `[Your Name]`  
Date: `[Submission Date]`

## Abstract

This project studies multi-intersection traffic signal control in a simulated urban road network using a combination of classical control policies and reinforcement learning. The work is inspired by recent multi-agent traffic signal control research, especially the MATLIT paper [1], but it does not attempt a full reproduction of that system. Instead, the project builds a practical benchmark on the `sumo-rl` RESCO 4x4 grid [2], [4] and compares three classical baselines, Fixed-Time, Random, and MaxPressure, against two shared-policy reinforcement learning methods, Shared DQN and Shared Double DQN.

All methods were evaluated under the same network, time horizon, and random seeds to keep the comparison fair. A five-seed robustness evaluation shows that MaxPressure is the strongest overall controller in this implementation. Shared DQN performs very well on most seeds and reaches competitive waiting-time results in its best runs, but it is not robust because one seed collapses badly and causes large variance. Shared Double DQN provides a second reinforcement learning comparison and is more stable than Shared DQN in this experiment, but it still does not outperform MaxPressure. Overall, the results suggest that shared-policy value-based reinforcement learning is promising for coordinated traffic signal control, while also showing that robustness remains a key weakness relative to strong hand-crafted baselines.

## 1. Introduction

Traffic signal timing has a direct effect on congestion, delay, and queue formation in urban networks. Traditional controllers often rely on fixed schedules or simple rules that cannot adapt well to changing traffic conditions. This has motivated a large body of research in adaptive traffic signal control, including reinforcement learning methods that learn control policies from interaction with the environment [8].

The central challenge is that traffic signal control is naturally a multi-agent problem. Each intersection affects nearby intersections, and decisions that improve one local queue can make conditions worse elsewhere in the network. A reasonable control system therefore needs to balance local responsiveness with some form of coordination.

This project explores that idea on a 4x4 urban traffic grid. Rather than training a separate independent agent for each intersection or building a very large centralized controller, the project uses a shared-policy design. In this setup, a single neural network is reused across all intersections. Each traffic signal is still controlled individually, but all signals learn through one common policy. This is a practical compromise between full decentralization and full centralization, and it fits the scale of a course project.

The main goal of the project is not to claim a full reproduction of MATLIT or related transformer-based methods. The goal is to build a credible experimental comparison between classical traffic control baselines and shared-policy reinforcement learning baselines, then analyze which approach works best under fair evaluation.

## 2. Related Work and Motivation

Recent work in traffic signal control has increasingly treated the problem as a cooperative multi-agent learning task [8]. Representative learning-based approaches include PressLight [9], which connects reinforcement learning with max-pressure ideas, and CoLight [10], which uses graph attention to improve network-level coordination. The MATLIT paper is especially relevant because it extends that broader line of work toward transformer-based cooperative control and compares learned methods against strong classical baselines such as MaxPressure [1], [5]. This project is motivated by that comparison mindset, but the final results here also highlight something equally important in reinforcement learning for control: robustness across seeds can matter as much as best-case performance.

Reproducing that full experimental stack was outside the scope of this project. The paper-level methods are significantly more complex and require more engineering effort, training time, and evaluation breadth than is practical here. Instead, this project adopts the broader idea behind that line of work: evaluate whether learned cooperative control can outperform simple baselines and compete with a strong adaptive heuristic such as MaxPressure.

That motivation led to the following design choices:

- include both weak and strong classical baselines
- include more than one reinforcement learning method
- keep the comparison fair by using the same environment and seeds for all methods
- prefer a shared-policy design to reduce sample inefficiency and implementation overhead

In that sense, the project is better described as a paper-inspired benchmark study than a direct paper reproduction.

## 3. Environment and Task Setup

The experiments use the RESCO `grid4x4` network distributed with `sumo-rl` [2], [4]. This network contains 16 signalized intersections arranged in a 4x4 layout. All simulations are run in SUMO [3] through the `eclipse-sumo` Python package, with `sumo-rl` providing the traffic signal control interface [4].

The environment configuration used in the final experiments is:

- network: RESCO `grid4x4`
- simulation length: 600 seconds
- control interval (`delta_time`): 5 seconds
- yellow time: 3 seconds
- minimum green: 5 seconds
- maximum green: 60 seconds
- reward function: `diff-waiting-time`
- seeds for fair evaluation: `42`, `43`, `44`, `45`, and `46`

The reward function measures changes in waiting time rather than raw throughput. This matters because it biases learning toward reducing congestion and queue accumulation, which is consistent with the project’s main evaluation metrics.

Each experiment reports the following metrics:

- mean reward
- final system total waiting time
- final system mean waiting time
- final system total stopped vehicles
- final system mean speed
- final agent-level accumulated waiting time

These metrics are logged to CSV and later aggregated across seeds.

## 4. Methods

**Figure 1. Project pipeline and evaluation workflow.**  
`[Insert rendered version of report/figures/PROJECT_PIPELINE_DIAGRAM.md here]`

### 4.1 Fixed-Time

The Fixed-Time controller cycles through the available green phases according to a deterministic schedule. Each intersection receives a phase offset so that the entire grid does not switch phases in perfect synchrony. This method is simple and fast, but it does not react to actual traffic conditions.

### 4.2 Random

The Random baseline selects a valid phase uniformly at random for each traffic signal. This is not expected to be competitive, but it is useful as a weak baseline because it shows how much performance comes from learning or domain knowledge rather than chance.

### 4.3 MaxPressure

MaxPressure is the strongest classical baseline in the project. For each candidate green phase, it estimates pressure as the difference between halted vehicles on incoming lanes and halted vehicles on outgoing lanes, then selects the phase with the largest pressure. This makes it a reactive and adaptive controller that is known to perform well in traffic signal control [5].

### 4.4 Shared DQN

Shared DQN is the main learned method. A single Q-network is shared across all 16 intersections. At each decision step, every intersection feeds its local observation into the same network, and the network outputs Q-values for the available actions. Each intersection then acts independently using those Q-values, but all experiences are stored in one shared replay buffer.

This design has two major advantages:

- it reuses data across intersections, which improves sample efficiency
- it avoids the complexity of training 16 fully separate models

Training uses standard DQN components [6]:

- replay buffer capacity: 50,000 transitions
- batch size: 256
- discount factor: 0.99
- Adam optimizer with learning rate `1e-3`
- target network updates every 500 gradient steps
- epsilon-greedy exploration from `1.0` down to `0.05`

The final version used 200 training episodes per seed, because the 100-episode run was promising but not yet optimal.

### 4.5 Shared Double DQN

Shared Double DQN uses the same shared-policy structure as Shared DQN, but replaces the DQN target with a Double DQN target. In practice, the online network selects the next action, while the target network evaluates that action. This reduces overestimation bias in Q-learning and can improve stability in some settings [7].

The rest of the training pipeline is intentionally similar to Shared DQN so that the comparison between the two learned methods is meaningful.

## 5. Experimental Setup

The final experiments were designed to make the comparison between methods as fair as possible.

First, all methods were evaluated on the same 4x4 RESCO network with the same 600-second horizon. Second, all reported final results used the same five random seeds, `42`, `43`, `44`, `45`, and `46`. Third, the same logging and aggregation scripts were used to collect results for all methods.

The classical baselines were evaluated for one episode per seed because they do not involve learning. The reinforcement learning methods were trained separately for each seed and then evaluated on one final episode for that same seed. Shared DQN was trained for 200 episodes per seed in the final run, while Shared Double DQN was kept at 100 episodes per seed because it was already clearly weaker in preliminary comparisons.

The final comparison therefore reflects:

- one identical environment setup
- one identical evaluation horizon
- one identical seed set
- one common aggregation pipeline

This is an important strength of the project because it avoids comparing single-run anecdotes against seed-averaged baselines.

## 6. Results

Table 1 shows the final seed-averaged comparison.

| Method | Mean Waiting Time (s) | Total Waiting Time (s) | Stopped Vehicles | Mean Speed |
|---|---:|---:|---:|---:|
| Fixed-Time | 199.40 +/- 1.66 | 19620.20 +/- 88.84 | 76.80 +/- 2.17 | 2.69 +/- 0.27 |
| Random | 6.22 +/- 0.23 | 322.20 +/- 11.17 | 13.00 +/- 1.41 | 8.34 +/- 0.37 |
| MaxPressure | 0.50 +/- 0.39 | 19.80 +/- 15.27 | 4.00 +/- 2.55 | 9.84 +/- 1.12 |
| Shared DQN | 2.72 +/- 5.42 | 126.20 +/- 255.39 | 4.40 +/- 2.07 | 10.10 +/- 0.73 |
| Shared Double DQN | 0.87 +/- 0.08 | 34.80 +/- 3.42 | 6.80 +/- 1.79 | 8.87 +/- 0.70 |

Several patterns stand out immediately.

First, Fixed-Time is dramatically worse than every adaptive method. Its waiting time is two orders of magnitude larger than that of MaxPressure and far worse than either learned controller. This confirms that a static schedule is not adequate for this network.

Second, Random performs much better than Fixed-Time but remains far behind the stronger controllers. This is useful because it shows that simply changing phases frequently is not enough; the policy still needs some meaningful control logic.

Third, MaxPressure remains a very strong baseline. Even though it is hand-crafted rather than learned, it achieves excellent values on all major metrics. This is important because it prevents the evaluation from becoming trivial. If the only baselines were Fixed-Time and Random, the reinforcement learning results would be far less convincing.

The main result of the five-seed robustness evaluation is that MaxPressure is the best overall controller in this study. It achieves the lowest mean waiting time and total waiting time once seed-averaged stability is taken into account:

- mean waiting time: `0.50` for MaxPressure vs `0.87` for Shared Double DQN and `2.72` for Shared DQN
- total waiting time: `19.80` for MaxPressure vs `34.80` for Shared Double DQN and `126.20` for Shared DQN

As shown in Figure 2 and Figure 3, the five-seed averages make the ranking clear: MaxPressure is the strongest method on the two main delay-related metrics, while the learned methods remain competitive but do not surpass it under robust evaluation.

**Figure 2. Mean waiting time comparison across methods.**  
`[Insert results/plots/fair_comparison_mean_waiting_time.png here]`

**Figure 3. Total waiting time comparison across methods.**  
`[Insert results/plots/fair_comparison_total_waiting_time.png here]`

This result is meaningful because it comes from a fair seed-averaged comparison rather than a single favorable run. It also changes the interpretation of the project in an important way. Earlier three-seed runs suggested that Shared DQN might outperform MaxPressure on delay-related metrics. However, the expanded five-seed evaluation revealed one severe Shared DQN failure case on seed `46`, which caused a large increase in mean waiting time and total waiting time. The more defensible conclusion is therefore not that Shared DQN is best overall, but that it can be highly competitive when it trains successfully while still lacking the robustness of MaxPressure.

**Figure 4. Final stopped-vehicle comparison across methods.**  
`[Insert results/plots/fair_comparison_total_stopped.png here]`

Figure 4 supports the same interpretation from another angle. MaxPressure still keeps the lowest stopped-vehicle count on average, while Shared Double DQN and Shared DQN both remain in a reasonable range but do not consistently improve on the classical baseline.

Shared Double DQN serves as a useful second learned baseline. It does not outperform MaxPressure, but it is notably more stable than Shared DQN in the five-seed evaluation. Its standard deviation is much smaller, and it avoids the catastrophic outlier seen in Shared DQN. This suggests that, in the current setup, Double DQN offers a better robustness tradeoff even though its average performance still trails the strongest classical baseline.

Finally, the 200-episode Shared DQN runs still matter because they show that the method can learn strong policies. Four of the five seeds remain very good. But the five-seed result shows that additional training time alone is not enough if stability problems remain. Figure 5 is useful here because it gives a qualitative view of how Shared DQN and MaxPressure behave over the course of an episode rather than only at the end. Figure 6 complements that view by showing the training trend for Shared DQN across episodes.

**Figure 5. Shared DQN versus MaxPressure mean waiting time over simulation time.**  
`[Insert results/plots/dqn_vs_maxpressure_waiting_time_over_time.png here]`

**Figure 6. Shared DQN training curve (mean reward over training).**  
`[Insert results/plots/shared_dqn_mean_reward_curve.png here]`

## 7. Discussion

The strongest design decision in this project was the move away from a centralized joint-action formulation toward a shared-policy formulation. The earlier centralized PPO-style attempt was not practical for this problem because the joint action space over 16 intersections is too large and unstable for a simple course-project implementation. The shared-policy approach is much more manageable: it treats each intersection as an instance of the same control problem and allows one model to learn from all intersections together.

That shared-policy idea appears to be the main reason the learned methods can be competitive at all. It allows the model to collect far more relevant state-action transitions than a single isolated controller would see, while still preserving local decision making at each intersection.

Another important observation is that classical heuristics should not be underestimated. MaxPressure is not just a baseline to be beaten easily. It is strong because it captures a real traffic control principle: relieve the most imbalanced flows first. The final results reflect that. In the robust five-seed setting, MaxPressure is still the best overall method.

From a project perspective, this is actually a stronger outcome than a simplistic “RL beats everything” story. The experiments revealed a meaningful tradeoff: shared-policy reinforcement learning can produce excellent performance on some runs, but it may also suffer from instability that is hidden by smaller evaluations.

## 8. Limitations

This project has several limitations that should be stated clearly.

First, it is not a full reproduction of MATLIT [1]. The project does not implement transformer-based MATLIT itself, nor does it reproduce TSAC, MASAC, MAT, or CoLight. It only borrows the broader motivation of coordinated multi-agent traffic signal control.

Second, the evaluation is limited to one standard benchmark network, the RESCO 4x4 grid, with five seeds. That is stronger than the earlier three-seed setup, but it is still narrower than the evaluation typically expected in a research paper.

Third, the reward function and demand pattern come directly from the `sumo-rl` benchmark setup. This improves reproducibility, but it also means the study does not explore other traffic distributions or custom reward definitions.

Fourth, some exploratory reinforcement learning variants, especially actor-critic and PPO-style shared policies, were unstable in this environment. Even the final Shared DQN method shows instability across seeds. Those results are part of the engineering story of the project, but they also limit how strongly the learned methods can be claimed as reliable controllers.

Finally, the learned methods do not have the same robustness profile. Shared DQN can achieve excellent runs, but its variance is very large. Shared Double DQN is more stable, but weaker on average than MaxPressure. Any conclusion should therefore balance best-case learned performance against seed-averaged robustness.

## 9. Conclusion

This project developed a practical benchmark for urban traffic signal control on a 4x4 SUMO grid and compared three classical baselines with two shared-policy reinforcement learning methods. The five-seed robustness evaluation shows that MaxPressure is the strongest overall controller in this implementation.

At the same time, the project also shows that shared-policy reinforcement learning remains promising. Shared DQN can produce very strong policies, but it is unstable across seeds in the current setup, while Shared Double DQN is more stable but still weaker than MaxPressure on average.

The main contribution of the project is therefore not a full reproduction of MATLIT, but a credible, reproducible comparison showing both the potential and the current robustness limits of shared-policy value-based reinforcement learning for coordinated traffic signal control in this benchmark setting.

## 10. References

[1] B. Liu, K. Su, E. Wang, W. Han, L. Wu, J. Wang, and C. Qiao, "MATLIT: MAT-Based Cooperative Reinforcement Learning for Urban Traffic Signal Control," *IEEE Transactions on Intelligent Transportation Systems*, vol. 26, no. 5, pp. 6675-6689, May 2025, doi: 10.1109/TITS.2025.3536541.

[2] J. Ault and G. Sharon, "Reinforcement Learning Benchmarks for Traffic Signal Control," in *Proc. 35th Conf. Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track*, 2021.

[3] P. A. Lopez, M. Behrisch, L. Bieker-Walz, J. Erdmann, Y.-P. Flotterod, R. Hilbrich, L. Lucken, J. Rummel, P. Wagner, and E. Wiessner, "Microscopic Traffic Simulation using SUMO," in *Proc. 21st Int. Conf. Intelligent Transportation Systems (ITSC)*, 2018, pp. 2575-2582, doi: 10.1109/ITSC.2018.8569938.

[4] L. N. Alegre, *SUMO-RL: Reinforcement Learning Environments for Traffic Signal Control with SUMO*, GitHub repository, 2019. [Online]. Available: https://github.com/LucasAlegre/sumo-rl. Accessed: Apr. 21, 2026.

[5] P. Varaiya, "Max pressure control of a network of signalized intersections," *Transportation Research Part C: Emerging Technologies*, vol. 36, pp. 177-195, 2013, doi: 10.1016/j.trc.2013.08.014.

[6] V. Mnih et al., "Human-level control through deep reinforcement learning," *Nature*, vol. 518, no. 7540, pp. 529-533, 2015, doi: 10.1038/nature14236.

[7] H. van Hasselt, A. Guez, and D. Silver, "Deep Reinforcement Learning with Double Q-Learning," in *Proc. 30th AAAI Conf. Artificial Intelligence*, 2016, pp. 2094-2100, doi: 10.1609/AAAI.V30I1.10295.

[8] H. Wei, G. Zheng, V. V. Gayah, and Z. Li, "A Survey on Traffic Signal Control Methods," *CoRR*, vol. abs/1904.08117, 2019, doi: 10.48550/arXiv.1904.08117.

[9] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, and Z. Li, "PressLight: Learning Max Pressure Control to Coordinate Traffic Signals in Arterial Network," in *Proc. 25th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD)*, 2019, pp. 1290-1298, doi: 10.1145/3292500.3330949.

[10] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, and Z. Li, "CoLight: Learning Network-level Cooperation for Traffic Signal Control," in *Proc. 28th ACM Int. Conf. Information and Knowledge Management (CIKM)*, 2019, pp. 1913-1922, doi: 10.1145/3357384.3357902.
