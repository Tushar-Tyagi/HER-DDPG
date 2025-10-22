# Hindsight Experience Replay with DDPG

PyTorch implementation of Hindsight Experience Replay (HER) combined with Deep Deterministic Policy Gradient (DDPG) for goal-conditioned reinforcement learning tasks.

## Overview

This project implements the [HER paper](https://arxiv.org/abs/1707.01495) which enables learning from sparse binary rewards by replaying episodes with different goals. The implementation includes comprehensive training, visualization, and analysis tools.

## Supported Environments

### 1. Gymnasium Robotics Environments
- FetchReach-v2
- FetchPush-v4
- FetchSlide-v2
- FetchPick-and-Place-v2

### 2. Bit-Flipping Environment
Implementation of the motivating example from Section 3.1 of the HER paper:
- State space: {0,1}ⁿ (n-dimensional binary vectors)
- Action space: {0,1,...,n-1} (flip i-th bit)
- Reward: -1 until goal state is reached, 0 at goal
- Challenge: Standard RL fails for n > 40 due to sparse rewards
- Solution: HER learns efficiently by replaying with achieved states as goals

## Installation

```bash
# Install package and dependencies
pip install -r requirements.txt
pip install -e .
```

## Usage

### Training on Fetch Environments

Basic training with default parameters:
```bash
python train.py --env FetchReach-v2 --epochs 200 --strategy future
```

Advanced training with parallel environments and custom hyperparameters:
```bash
python train.py \
    --env FetchPush-v4 \
    --epochs 200 \
    --num-parallel 8 \
    --strategy future \
    --n-goals 4 \
    --actor-lr 1e-3 \
    --critic-lr 1e-3 \
    --batch-size 256 \
    --wandb  # Enable Weights & Biases logging
```

### Training on Bit-Flipping Environment

Train with different bit lengths (n):
```bash
# Start with small n
python train.py --bitflip --n-bits 10

# Medium difficulty
python train.py --bitflip --n-bits 30

# Challenging case from paper
python train.py --bitflip --n-bits 50
```

Additional parameters for bit-flipping:
```bash
python train.py \
    --bitflip \
    --n-bits 40 \
    --epochs 200 \
    --strategy future \
    --n-goals 4 \
    --actor-lr 1e-3 \
    --critic-lr 1e-3 \
    --batch-size 256 \
    --num-parallel 4
```

### Monitoring Training Progress

The training progress can be monitored in real-time using TensorBoard:
```bash
tensorboard --logdir runs
```

This will show:
- Training and evaluation success rates
- Average rewards
- Actor and critic losses
- Buffer size and other metrics

### Visualization

The project includes various visualization tools:

```bash
# Visualize real-time policy execution
python visualize.py --checkpoint checkpoints/her_ddpg_final.pt --mode realtime

# Generate trajectory animation
python visualize.py --checkpoint checkpoints/her_ddpg_final.pt --mode trajectory

# Analyze goal distribution
python visualize.py --checkpoint checkpoints/her_ddpg_final.pt --mode distribution

# Plot learning curves from TensorBoard logs
python visualize.py --checkpoint checkpoints/her_ddpg_final.pt --mode learning_curves

# Generate all visualizations
python visualize.py --checkpoint checkpoints/her_ddpg_final.pt --mode all
```

Visualization outputs include:
- Real-time policy execution in the environment
- 3D trajectory animations
- Goal distribution analysis
- Learning curves from training metrics
- Success rate distributions

## Project Structure

```
.
├── her_ddpg/
│   ├── __init__.py
│   ├── config.py           # Configuration parameters
│   ├── her_ddpg.py        # Main agent implementation
│   ├── replay_buffer.py    # HER replay buffer
│   ├── environments/       # Environment wrappers
│   │   ├── parallel_env.py # Parallel environment wrapper
│   │   └── bit_flip_env.py # Bit-flipping environment
│   └── networks/          # Actor and critic networks
├── checkpoints/           # Saved model checkpoints
├── runs/                  # TensorBoard logs
├── visualizations/        # Generated visualizations
├── tests/                # Unit tests
└── requirements.txt      # Project dependencies

## HER Strategies

The implementation supports multiple HER strategies for sampling additional goals:
- `future`: Sample goals from future states in the same episode (default)
- `final`: Use the final achieved state as goal
- `episode`: Sample goals from any state in the episode
- `random`: Sample goals from any state seen during training

## References

1. [Hindsight Experience Replay (Andrychowicz et al., 2017)](https://arxiv.org/abs/1707.01495)
2. [DDPG (Lillicrap et al., 2015)](https://arxiv.org/abs/1509.02971)

## License

This project is licensed under the MIT License - see the LICENSE file for details
├── train.py              # Training script
└── visualize.py          # Visualization tools
```

## Key Features

- Goal-conditioned policy and value networks
- HER with multiple goal selection strategies (final, future, episode, random)
- Parallel environment training for faster data collection
- Comprehensive visualization tools
- Real-time monitoring with TensorBoard
- Optional Weights & Biases integration
- Sparse binary rewards
- Compatible with OpenAI Gym goal-based environments

## Logging and Analysis

### TensorBoard
Training metrics are automatically logged to TensorBoard under the `runs` directory. View them with:
```bash
tensorboard --logdir runs
```

### Weights & Biases (Optional)
Enable W&B logging by adding the `--wandb` flag during training:
```bash
python train.py --env FetchReach-v2 --epochs 200 --wandb
```

## Running Tests

```bash
python tests/test_her_buffer.py
```

## References

1. [Hindsight Experience Replay (Andrychowicz et al., 2017)](https://arxiv.org/abs/1707.01495)
2. [DDPG (Lillicrap et al., 2015)](https://arxiv.org/abs/1509.02971)
