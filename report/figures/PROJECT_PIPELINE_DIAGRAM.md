# Project Pipeline Diagram

Use the Mermaid diagram below as the source for the architecture / workflow figure in the report.

```mermaid
flowchart LR
    A["SUMO + sumo-rl RESCO grid4x4 environment"] --> B["Per-intersection observations"]
    B --> C["Shared DQN / Shared Double DQN policy network"]
    C --> D["Per-intersection phase actions"]
    D --> A

    A --> E["Rewards: diff-waiting-time"]
    E --> F["Shared replay buffer"]
    B --> F
    D --> F
    F --> G["Mini-batch updates"]
    G --> C

    H["Classical baselines: Fixed-Time / Random / MaxPressure"] --> A

    A --> I["Evaluation logs"]
    I --> J["Per-seed CSV summaries"]
    J --> K["Seed-averaged comparison tables"]
    K --> L["Report plots and final analysis"]
```

Suggested caption:

`Figure X. End-to-end project pipeline showing the SUMO-based traffic control environment, shared-policy reinforcement learning loop, baseline evaluation, and final reporting workflow.`
