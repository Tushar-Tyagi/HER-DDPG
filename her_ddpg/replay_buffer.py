import numpy as np
import torch
from collections import deque

class HindsightExperienceReplayBuffer:
    """
    Replay buffer for Hindsight Experience Replay (HER).
    
    Stores full episodes and creates additional transitions
    by relabeling goals with achieved states.
    """
    def __init__(
        self,
        buffer_size,
        state_dim,
        action_dim,
        goal_dim,
        n_sampled_goal=4,
        goal_selection_strategy='future',
        reward_func=None
    ):
        """
        Args:
            buffer_size: Maximum number of transitions to store
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            goal_dim: Dimension of goal space
            n_sampled_goal: Number of additional goals to sample per transition
            goal_selection_strategy: How to sample goals ('final', 'future', 'episode', 'random')
            reward_func: Function to compute reward given (state, action, goal)
        """
        self.buffer_size = buffer_size
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.goal_dim = goal_dim
        self.n_sampled_goal = n_sampled_goal
        self.goal_selection_strategy = goal_selection_strategy
        self.reward_func = reward_func
        
        # Storage for transitions
        self.states = np.zeros((buffer_size, state_dim))
        self.actions = np.zeros((buffer_size, action_dim))
        self.next_states = np.zeros((buffer_size, state_dim))
        self.rewards = np.zeros((buffer_size, 1))
        self.dones = np.zeros((buffer_size, 1))
        self.goals = np.zeros((buffer_size, goal_dim))
        self.achieved_goals = np.zeros((buffer_size, goal_dim))
        self.next_achieved_goals = np.zeros((buffer_size, goal_dim))
        
        self.ptr = 0
        self.size = 0
        
        # Temporary storage for current episode
        self.current_episode = {
            'states': [],
            'actions': [],
            'next_states': [],
            'rewards': [],
            'dones': [],
            'goals': [],
            'achieved_goals': [],
            'next_achieved_goals': []
        }
    
    def store_transition(self, state, action, next_state, reward, done, 
                        goal, achieved_goal, next_achieved_goal):
        """
        Store a transition in the current episode buffer.
        """
        self.current_episode['states'].append(state)
        self.current_episode['actions'].append(action)
        self.current_episode['next_states'].append(next_state)
        self.current_episode['rewards'].append(reward)
        self.current_episode['dones'].append(done)
        self.current_episode['goals'].append(goal)
        self.current_episode['achieved_goals'].append(achieved_goal)
        self.current_episode['next_achieved_goals'].append(next_achieved_goal)
    
    def store_episode(self):
        """
        Store the current episode with HER goal relabeling.
        This is called at the end of each episode.
        """
        episode_length = len(self.current_episode['states'])
        
        if episode_length == 0:
            return
        
        # Convert lists to numpy arrays
        states = np.array(self.current_episode['states'])
        actions = np.array(self.current_episode['actions'])
        next_states = np.array(self.current_episode['next_states'])
        rewards = np.array(self.current_episode['rewards'])
        dones = np.array(self.current_episode['dones'])
        goals = np.array(self.current_episode['goals'])
        achieved_goals = np.array(self.current_episode['achieved_goals'])
        next_achieved_goals = np.array(self.current_episode['next_achieved_goals'])
        
        # Store original transitions
        for t in range(episode_length):
            self._store_single_transition(
                states[t], actions[t], next_states[t], rewards[t], 
                dones[t], goals[t], achieved_goals[t], next_achieved_goals[t]
            )
        
        # HER: Store additional transitions with relabeled goals
        for t in range(episode_length):
            # Sample additional goals for replay
            sampled_goals = self._sample_goals(t, episode_length, achieved_goals)
            
            for new_goal in sampled_goals:
                # Recompute reward with new goal
                new_reward = self.reward_func(
                    next_achieved_goals[t], 
                    new_goal
                )
                
                # Check if done with new goal
                new_done = self._is_success(next_achieved_goals[t], new_goal)
                
                self._store_single_transition(
                    states[t], actions[t], next_states[t], 
                    new_reward, new_done, new_goal, 
                    achieved_goals[t], next_achieved_goals[t]
                )
        
        # Clear episode buffer
        self.current_episode = {k: [] for k in self.current_episode.keys()}
    
    def _store_single_transition(self, state, action, next_state, reward, 
                                 done, goal, achieved_goal, next_achieved_goal):
        """
        Store a single transition in the replay buffer.
        """
        idx = self.ptr % self.buffer_size
        
        self.states[idx] = state
        self.actions[idx] = action
        self.next_states[idx] = next_state
        self.rewards[idx] = reward
        self.dones[idx] = done
        self.goals[idx] = goal
        self.achieved_goals[idx] = achieved_goal
        self.next_achieved_goals[idx] = next_achieved_goal
        
        self.ptr += 1
        self.size = min(self.size + 1, self.buffer_size)
    
    def _sample_goals(self, t, episode_length, achieved_goals):
        """
        Sample goals for HER according to the goal selection strategy.
        
        Args:
            t: Current timestep in episode
            episode_length: Total length of episode
            achieved_goals: Array of achieved goals in episode
            
        Returns:
            List of sampled goals
        """
        sampled_goals = []
        
        for _ in range(self.n_sampled_goal):
            if self.goal_selection_strategy == 'final':
                # Use the final achieved state as goal
                goal = achieved_goals[-1]
                
            elif self.goal_selection_strategy == 'future':
                # Sample from future achieved states in same episode
                if t < episode_length - 1:
                    future_idx = np.random.randint(t + 1, episode_length)
                    goal = achieved_goals[future_idx]
                else:
                    goal = achieved_goals[-1]
                    
            elif self.goal_selection_strategy == 'episode':
                # Sample from any state in the episode
                idx = np.random.randint(0, episode_length)
                goal = achieved_goals[idx]
                
            elif self.goal_selection_strategy == 'random':
                # Sample from any state seen so far in training
                if self.size > 0:
                    idx = np.random.randint(0, self.size)
                    goal = self.achieved_goals[idx]
                else:
                    goal = achieved_goals[-1]
            else:
                raise ValueError(f"Unknown strategy: {self.goal_selection_strategy}")
            
            sampled_goals.append(goal)
        
        return sampled_goals
    
    def _is_success(self, achieved_goal, desired_goal, threshold=0.05):
        """
        Check if the achieved goal is close enough to desired goal.
        """
        distance = np.linalg.norm(achieved_goal - desired_goal)
        return distance < threshold
    
    def sample(self, batch_size, device='cpu'):
        """
        Sample a batch of transitions from the buffer.
        
        Returns:
            Dictionary with batched transitions
        """
        indices = np.random.randint(0, self.size, size=batch_size)
        
        batch = {
            'states': torch.FloatTensor(self.states[indices]).to(device),
            'actions': torch.FloatTensor(self.actions[indices]).to(device),
            'next_states': torch.FloatTensor(self.next_states[indices]).to(device),
            'rewards': torch.FloatTensor(self.rewards[indices]).to(device),
            'dones': torch.FloatTensor(self.dones[indices]).to(device),
            'goals': torch.FloatTensor(self.goals[indices]).to(device),
        }
        
        return batch
    
    def __len__(self):
        return self.size
