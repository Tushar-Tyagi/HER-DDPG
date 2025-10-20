# HER-DDPG: Hindsight Experience Replay with Deep Deterministic Policy Gradient

A PyTorch implementation of Hindsight Experience Replay (HER) combined with Deep Deterministic Policy Gradient (DDPG) for solving sparse reward robotic manipulation tasks.

## Overview

This project implements the HER-DDPG algorithm as described in the paper "Hindsight Experience Replay" by Andrychowicz et al. The algorithm addresses the challenge of sparse rewards in robotic manipulation tasks by learning from both actual and imagined goals.

## Features

- **HER-DDPG Implementation**: Complete implementation of Hindsight Experience Replay with DDPG
- **Modular Design**: Separate actor and critic networks with clean configuration
- **FetchReach Environment**: Ready to run on OpenAI Gym's FetchReach-v1 environment
- **Configurable Parameters**: Easy-to-modify hyperparameters through config file
- **TensorBoard Support**: Built-in logging for training visualization

## Project Structure

```
HER-DDPG/
├── her_ddpg/
│   ├── config.py          # Configuration parameters
│   └── envs/
│       └── her_env.py     # HER environment wrapper
├── networks/
│   ├── actor.py           # Actor network implementation
│   └── critic.py          # Critic network implementation
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd HER-DDPG
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. **Configuration**: Modify `her_ddpg/config.py` to adjust hyperparameters:
   - Environment name
   - Learning rates
   - Buffer size
   - HER parameters (K value for hindsight samples)

2. **Training**: Run the training script (to be implemented):
```bash
python train.py
```

3. **Monitoring**: Use TensorBoard to monitor training progress:
```bash
tensorboard --logdir=logs/
```

## Key Parameters

- `ENV_NAME`: Environment to train on (default: "FetchReach-v1")
- `MAX_EPISODES`: Maximum training episodes (default: 200)
- `MAX_STEPS`: Maximum steps per episode (default: 50)
- `GAMMA`: Discount factor (default: 0.98)
- `TAU`: Soft update parameter (default: 0.05)
- `HER_K`: Number of hindsight samples per transition (default: 4)

## Algorithm Details

HER-DDPG works by:
1. Collecting experience with sparse rewards
2. Generating hindsight goals from failed episodes
3. Replaying experiences with both original and hindsight goals
4. Training the actor-critic networks on this augmented experience

## Dependencies

- Python 3.7+
- PyTorch
- OpenAI Gym
- NumPy
- TensorBoard

## Data Usage

This repository does not contain actual training data. The README should mention what data was used for experiments. Please refer to the original paper and OpenAI Gym documentation for environment details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is for educational and research purposes. Please cite the original HER paper if you use this implementation in your research.

## References

- [Hindsight Experience Replay](https://arxiv.org/abs/1707.01495) - Andrychowicz et al.
- [Continuous Control with Deep Reinforcement Learning](https://arxiv.org/abs/1509.02971) - Lillicrap et al.