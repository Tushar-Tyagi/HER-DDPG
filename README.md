# Hindsight Experience Replay with DDPG

PyTorch implementation of Hindsight Experience Replay (HER) combined with Deep Deterministic Policy Gradient (DDPG) for goal-conditioned reinforcement learning tasks.

## Overview

This project implements the [HER paper](https://arxiv.org/abs/1707.01495) which enables learning from sparse binary rewards by replaying episodes with different goals.

## Installation

`pip install -r requirements.txt`

## Usage

### Training
`python scripts/train.py –env FetchReach-v2 –epochs 200 –strategy future`

### Evaluation
`python scripts/evaluate.py –checkpoint checkpoints/her_ddpg_epoch_200.pt`

## Project Structure

- `her_ddpg/her_ddpg`: Agent implementations
- `her_ddpg/networks/`: Actor and Critic networks
- `her_ddpg/replay_buffer`: HER replay buffer
- `scripts/`: Training and evaluation scripts

## Key Features

- Goal-conditioned policy and value networks
- HER with multiple goal selection strategies (final, future, episode, random)
- Sparse binary rewards
- Compatible with OpenAI Gym goal-based environments

## Results

Training curves and results will be logged to TensorBoard and/or Weights & Biases.

## References

1. [Hindsight Experience Replay (Andrychowicz et al., 2017)](https://arxiv.org/abs/1707.01495)
2. [DDPG (Lillicrap et al., 2015)](https://arxiv.org/abs/1509.02971)


# Install package
pip install -e .

# Run tests
python tests/test_her_buffer.py

# Train on FetchReach
python scripts/train.py --env FetchReach-v2 --epochs 50 --wandb

# Train on FetchPush
python scripts/train.py --env FetchPush-v2 --epochs 200 --strategy future --n-goals 4

# Basic training with 4 parallel environments
python scripts/train.py --env FetchReach-v2 --epochs 100 --num-parallel 4

# Advanced training with custom hyperparameters
python scripts/train.py \
    --env FetchPush-v2 \
    --epochs 200 \
    --num-parallel 8 \
    --strategy future \
    --n-goals 4 \
    --actor-lr 1e-3 \
    --critic-lr 1e-3 \
    --batch-size 256 \
    --wandb

# Quick test run
python scripts/train.py --epochs 10 --cycles 10 --num-parallel 2
