import torch
import torch.nn as nn
import torch.nn.functional as F

class Actor(nn.Module):
    """
    Actor network that takes state and goal as input
    and outputs continuous actions.
    """
    def __init__(self, state_dim, goal_dim, action_dim, hidden_dim=256, max_action=1.0):
        super(Actor, self).__init__()
        
        # Input is concatenation of state and goal
        input_dim = state_dim + goal_dim
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
        self.max_action = max_action
        
    def forward(self, state, goal):
        """
        Args:
            state: Current state observation
            goal: Desired goal state
        Returns:
            action: Continuous action in [-max_action, max_action]
        """
        x = torch.cat([state, goal], dim=-1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        action = self.max_action * torch.tanh(self.fc3(x))
        return action
