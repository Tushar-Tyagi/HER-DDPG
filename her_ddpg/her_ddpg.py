import torch
import torch.nn.functional as F
import numpy as np
import copy

from her_ddpg.networks.actor import Actor
from her_ddpg.networks.critic import Critic
from her_ddpg.replay_buffer import HindsightExperienceReplayBuffer

class HER_DDPG:
    """
    DDPG agent with Hindsight Experience Replay for goal-conditioned tasks.
    """
    def __init__(
        self,
        state_dim,
        action_dim,
        goal_dim,
        max_action=1.0,
        hidden_dim=256,
        actor_lr=1e-3,
        critic_lr=1e-3,
        gamma=0.98,
        tau=0.005,
        buffer_size=1_000_000,
        batch_size=256,
        n_sampled_goal=4,
        goal_selection_strategy='future',
        reward_func=None,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        use_her=True
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.goal_dim = goal_dim
        self.max_action = max_action
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.device = device
        
        # Initialize actor and critic networks
        self.actor = Actor(
            state_dim, goal_dim, action_dim, hidden_dim, max_action
        ).to(device)
        
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        
        self.critic = Critic(
            state_dim, goal_dim, action_dim, hidden_dim
        ).to(device)
        
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        
        # Initialize HER replay buffer
        self.replay_buffer = HindsightExperienceReplayBuffer(
            buffer_size=buffer_size,
            state_dim=state_dim,
            action_dim=action_dim,
            goal_dim=goal_dim,
            n_sampled_goal=n_sampled_goal,
            goal_selection_strategy=goal_selection_strategy,
            reward_func=reward_func,
            use_her=use_her
        )
        
    def select_action(self, state, goal, noise_scale=0.05, evaluate=False):
        """
        Select action using the current policy with dual exploration strategy.
        
        Args:
            state: Current state
            goal: Desired goal
            noise_scale: Scale of exploration noise (5% of action range)
            evaluate: If True, don't add noise or random actions
            
        Returns:
            action: Selected action
        """
        if not evaluate and np.random.random() < 0.2:
            # With 20% probability, sample uniform random action from valid action space
            action = np.random.uniform(-self.max_action, self.max_action, size=self.action_dim)
        else:
            # Otherwise use policy with Gaussian noise
            state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            goal = torch.FloatTensor(goal).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                action = self.actor(state, goal).cpu().numpy()[0]
                if not evaluate:
                    # Add Gaussian noise with 5% std dev of action range
                    noise = np.random.normal(0, noise_scale * self.max_action, size=action.shape)
                    action = np.clip(action + noise, -self.max_action, self.max_action)
        
        return action
    
    def update(self):
        """
        Perform one update step for both actor and critic networks.
        """
        if len(self.replay_buffer) < self.batch_size:
            return None, None
        
        # Sample batch from replay buffer
        batch = self.replay_buffer.sample(self.batch_size, self.device)
        
        states = batch['states']
        actions = batch['actions']
        next_states = batch['next_states']
        rewards = batch['rewards']
        dones = batch['dones']
        goals = batch['goals']
        
        # -------------------- Update Critic -------------------- #
        with torch.no_grad():
            # Compute target Q-value
            next_actions = self.actor_target(next_states, goals)
            target_q = self.critic_target(next_states, next_actions, goals)
            target_q = torch.clip(rewards + (1 - dones) * self.gamma * target_q, -1/(1-self.gamma), 0)
        
        # Get current Q-value
        current_q = self.critic(states, actions, goals)
        
        # Compute critic loss (MSE)
        critic_loss = F.mse_loss(current_q, target_q)
        
        # Optimize critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # -------------------- Update Actor -------------------- #
        # Compute actor loss (maximize Q-value)
        predicted_actions = self.actor(states, goals)
        actor_loss = -self.critic(states, predicted_actions, goals).mean()
        
        # Optimize actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # -------------------- Update Target Networks -------------------- #
        self._soft_update(self.critic, self.critic_target)
        self._soft_update(self.actor, self.actor_target)
        
        return critic_loss.item(), actor_loss.item()
    
    def _soft_update(self, source, target):
        """
        Soft update of target network parameters.
        θ_target = τ*θ_source + (1 - τ)*θ_target
        """
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1.0 - self.tau) * target_param.data
            )
    
    def save(self, filepath):
        """Save model parameters."""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic_target': self.critic_target.state_dict(),
        }, filepath)
    
    def load(self, filepath):
        """Load model parameters."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_target.load_state_dict(checkpoint['actor_target'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
