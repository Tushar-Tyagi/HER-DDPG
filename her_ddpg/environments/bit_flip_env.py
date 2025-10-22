import numpy as np
import gymnasium as gym
from gymnasium import spaces

class BitFlipEnv(gym.Env):
    """
    Bit-flipping environment from the HER paper.
    State space: {0,1}^n
    Action space: {0,1,...,n-1}
    Reward: 0 if goal reached, -1 otherwise
    """
    def __init__(self, n_bits):
        super().__init__()
        self.n_bits = n_bits
        
        # Define action and observation spaces
        # Use continuous action space for DDPG with wider bounds
        self.action_space = spaces.Box(low=-2.0, high=2.0, shape=(n_bits,), dtype=np.float32)
        
        # State space is a binary vector of length n_bits
        self.observation_space = spaces.Dict({
            'observation': spaces.Box(low=0, high=1, shape=(n_bits,), dtype=np.int8),
            'achieved_goal': spaces.Box(low=0, high=1, shape=(n_bits,), dtype=np.int8),
            'desired_goal': spaces.Box(low=0, high=1, shape=(n_bits,), dtype=np.int8)
        })
        
        self.state = None
        self.goal = None

    def reset(self, *, seed=None, options=None):
        """Reset the environment to a new initial state."""
        if seed is not None:
            np.random.seed(seed)
        
        # Sample random initial state and goal
        self.state = np.random.randint(0, 2, self.n_bits, dtype=np.int8)
        self.goal = np.random.randint(0, 2, self.n_bits, dtype=np.int8)
        
        obs = {
            'observation': self.state.copy(),
            'achieved_goal': self.state.copy(),
            'desired_goal': self.goal.copy()
        }
        
        return obs, {}

    def step(self, action):
        """Execute action and return new state, reward, and done flag."""
        # Clip action to valid range
        action = np.clip(action, self.action_space.low, self.action_space.high)
        
        # Convert continuous action to discrete bit index
        # Use the largest absolute value to determine which bit to flip
        bit_to_flip = np.argmax(np.abs(action))
        
        # Flip the bit corresponding to the highest magnitude action
        self.state[bit_to_flip] = 1 - self.state[bit_to_flip]
        
        # Check if goal is achieved
        done = np.array_equal(self.state, self.goal)
        reward = 0.0 if done else -1.0
        
        obs = {
            'observation': self.state.copy(),
            'achieved_goal': self.state.copy(),
            'desired_goal': self.goal.copy()
        }
        
        return obs, reward, done, False, {}  # done, truncated, info

    def compute_reward(self, achieved_goal, desired_goal, info=None):
        """Compute reward for HER."""
        return 0.0 if np.array_equal(achieved_goal, desired_goal) else -1.0

    def close(self):
        """Clean up resources."""
        pass  # No resources to clean up for this environment

    def render(self):
        """Render the environment."""
        state_str = ''.join(str(x) for x in self.state)
        goal_str = ''.join(str(x) for x in self.goal)
        print(f"Current state: {state_str}")
        print(f"Goal state:    {goal_str}")
