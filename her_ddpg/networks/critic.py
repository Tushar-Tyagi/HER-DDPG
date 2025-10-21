import torch
import torch.nn as nn
import torch.nn.functional as F

class Critic(nn.Module):
    """
    Critic network that takes state, action, and goal as input
    and outputs Q-value.
    """
    def __init__(self, state_dim, goal_dim, action_dim, hidden_dim=256):
        super(Critic, self).__init__()
        
        # Input is concatenation of state, goal, and action
        input_dim = state_dim + goal_dim + action_dim
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        
    def forward(self, state, action, goal):
        """
        Args:
            state: Current state observation
            action: Action taken
            goal: Desired goal state
        Returns:
            q_value: Q-value estimate
        """
        x = torch.cat([state, action, goal], dim=-1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        q_value = self.fc3(x)
        # clip q_value to be between -1/1-gamma and 0
        # while using the value in optimizer.
        return q_value
