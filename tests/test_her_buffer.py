import numpy as np
from her_ddpg.replay_buffer import HindsightExperienceReplayBuffer

def test_her_buffer():
    """Test basic HER buffer functionality."""
    buffer = HindsightExperienceReplayBuffer(
        buffer_size=1000,
        state_dim=4,
        action_dim=2,
        goal_dim=3,
        n_sampled_goal=4,
        goal_selection_strategy='future',
        reward_func=lambda ag, g: -float(np.linalg.norm(ag - g) > 0.05)
    )
    
    # Simulate an episode
    for t in range(10):
        state = np.random.randn(4)
        action = np.random.randn(2)
        next_state = np.random.randn(4)
        reward = -1.0
        done = False
        goal = np.random.randn(3)
        achieved_goal = np.random.randn(3)
        next_achieved_goal = np.random.randn(3)
        
        buffer.store_transition(
            state, action, next_state, reward, done,
            goal, achieved_goal, next_achieved_goal
        )
    
    buffer.store_episode()
    
    # Check that buffer has transitions (original + HER)
    assert len(buffer) > 10, "HER should create additional transitions"
    
    # Sample a batch
    batch = buffer.sample(batch_size=32)
    assert batch['states'].shape[0] == 32
    
    print("HER buffer test passed!")

if __name__ == "__main__":
    test_her_buffer()
