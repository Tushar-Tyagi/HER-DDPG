import gym
import numpy as np

class HindsightEnv(gym.Wrapper):
    def __init__(self, env, k):
        super().__init__(env)
        self.k = k

    def sample_her_transitions(self, episode_transitions):
        # episode_transitions: list of (obs, action, reward, next_obs, done, goal)
        her_transitions = []
        for idx, (o, a, r, o2, d, g) in enumerate(episode_transitions):
            future_idxs = np.random.choice(
                range(idx, len(episode_transitions)), self.k, replace=False
            )
            for j in future_idxs:
                new_goal = episode_transitions[j][5]
                # Recompute reward and done for new_goal
                new_r, new_d = self.env.compute_reward(o2['achieved_goal'], new_goal)
                her_transitions.append((o, a, new_r, o2, new_d, new_goal))
        return her_transitions
