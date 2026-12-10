# Multi-Agent Capture the Flag

## Overview

This project extends the original [Multi-Agent Particle Environment (MPE)](https://github.com/openai/multiagent-particle-envs) developed by OpenAI.

We modify the existing environment and simulation framework to implement a competitive, role-based multi-agent Capture the Flag environment.

Our contributions include:

- A custom Capture the Flag scenario with distinct offensive (seeker) and defensive (guard) roles.
- Flag pickup, tagging, respawning, and territory-based movement restrictions.
- Rule-based scripted opponent policies.
- An Advantage Actor-Critic (A2C) learning framework with centralized training and decentralized execution (CTDE).
- A two-stage sequential training curriculum.
- Four reward configurations and associated training experiments.

The original MPE codebase provides the underlying simulation framework, movement dynamics, and multi-agent environment interface.

## Instructions to Run

All training experiments are conducted using `updated_train.py`.

Before running an experiment, modify the following parameters
in the main block of `updated_train.py`:

- `run_dir`: Specify the output directory within `Results/`.
- `reward_mode`: Select one of the four reward configurations:
  - `"sparse"`
  - `"event"`
  - `"heuristic"`
  - `"combined"`

Ensure that the same reward mode is specified in both
`train_seekers()` and `train_guards()`.

From the root directory of the repository, run:

```bash
python updated_train.py
```

Both training stages run sequentially, with 2,000 episodes
per stage and a maximum of 200 timesteps per episode.

The following files are saved in the specified output directory:

- `metrics_stage1.csv`: Seeker training metrics.
- `metrics_stage2.csv`: Guard training metrics.
- `stage1_seeker_actor.pth`: Trained seeker policy.
- `stage2_guard_actor.pth`: Trained guard policy.

Use a unique output directory for each experiment to avoid
overwriting previous results.

## Rendering the Report

To generate the PDF report, run:

```bash
quarto render report.qmd --to pdf
```
