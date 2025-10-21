import gymnasium as gym
import numpy as np
import torch
from pathlib import Path
import argparse
from tqdm import tqdm
import wandb

from her_ddpg.her_ddpg import HER_DDPG

def compute_reward(achieved_goal, desired_goal, threshold=0.05):
    """
    Compute sparse binary reward.
    Returns 0 if goal is achieved, -1 otherwise.
    """
    distance = np.linalg.norm(achieved_goal - desired_goal)
    return 0.0 if distance < threshold else -1.0

def extract_goal_from_obs(observation):
    """
    Extract achieved goal and desired goal from observation dict.
    """
    if isinstance(observation, dict):
        achieved_goal = observation.get('achieved_goal', observation['observation'])
        desired_goal = observation.get('desired_goal', observation['observation'])
        state = observation['observation']
    else:
        # For non-dict observations, use the state as both achieved and desired
        state = observation
        achieved_goal = observation
        desired_goal = observation
    
    return state, achieved_goal, desired_goal

def train_her_ddpg(
    env_name='FetchReach-v2',
    num_epochs=200,
    num_cycles=50,
    num_episodes_per_cycle=16,
    num_updates_per_cycle=40,
    max_episode_steps=50,
    goal_selection_strategy='future',
    n_sampled_goal=4,
    seed=0,
    log_wandb=False
):
    """
    Main training loop for HER-DDPG.
    """
    # Set random seeds
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Initialize environment
    env = gym.make(env_name)
    eval_env = gym.make(env_name)
    
    # Get dimensions
    if isinstance(env.observation_space, gym.spaces.Dict):
        state_dim = env.observation_space['observation'].shape[0]
        goal_dim = env.observation_space['desired_goal'].shape[0]
    else:
        state_dim = env.observation_space.shape[0]
        goal_dim = state_dim
    
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    
    print(f"State dim: {state_dim}, Goal dim: {goal_dim}, Action dim: {action_dim}")
    
    # Initialize agent
    agent = HER_DDPG(
        state_dim=state_dim,
        action_dim=action_dim,
        goal_dim=goal_dim,
        max_action=max_action,
        goal_selection_strategy=goal_selection_strategy,
        n_sampled_goal=n_sampled_goal,
        reward_func=compute_reward
    )
    
    # Initialize logging
    if log_wandb:
        wandb.init(project="her-ddpg", config={
            "env_name": env_name,
            "num_epochs": num_epochs,
            "goal_selection_strategy": goal_selection_strategy,
            "n_sampled_goal": n_sampled_goal
        })
    
    # Training loop
    total_steps = 0
    
    for epoch in range(num_epochs):
        epoch_rewards = []
        epoch_successes = []
        
        for cycle in range(num_cycles):
            # Collect episodes
            for episode in range(num_episodes_per_cycle):
                obs, info = env.reset(seed=seed + total_steps)
                state, achieved_goal, desired_goal = extract_goal_from_obs(obs)
                
                episode_reward = 0
                done = False
                truncated = False
                step = 0
                
                while not (done or truncated) and step < max_episode_steps:
                    # Select action
                    action = agent.select_action(state, desired_goal, noise_scale=0.1)
                    
                    # Step environment
                    next_obs, reward, done, truncated, info = env.step(action)
                    next_state, next_achieved_goal, _ = extract_goal_from_obs(next_obs)
                    
                    # Recompute reward using sparse reward function
                    reward = compute_reward(next_achieved_goal, desired_goal)
                    
                    # Store transition in episode buffer
                    agent.replay_buffer.store_transition(
                        state, action, next_state, reward, done or truncated,
                        desired_goal, achieved_goal, next_achieved_goal
                    )
                    
                    state = next_state
                    achieved_goal = next_achieved_goal
                    episode_reward += reward
                    step += 1
                    total_steps += 1
                
                # Store episode with HER
                agent.replay_buffer.store_episode()
                
                epoch_rewards.append(episode_reward)
                success = info.get('is_success', episode_reward > -max_episode_steps)
                epoch_successes.append(float(success))
            
            # Update agent
            for _ in range(num_updates_per_cycle):
                critic_loss, actor_loss = agent.update()
        
        # Evaluation
        eval_successes = []
        for _ in range(10):
            obs, info = eval_env.reset()
            state, _, desired_goal = extract_goal_from_obs(obs)
            
            done = False
            truncated = False
            step = 0
            
            while not (done or truncated) and step < max_episode_steps:
                action = agent.select_action(state, desired_goal, evaluate=True)
                obs, _, done, truncated, info = eval_env.step(action)
                state, _, _ = extract_goal_from_obs(obs)
                step += 1
            
            success = info.get('is_success', False)
            eval_successes.append(float(success))
        
        # Logging
        avg_reward = np.mean(epoch_rewards)
        avg_train_success = np.mean(epoch_successes)
        avg_eval_success = np.mean(eval_successes)
        
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print(f"  Avg Reward: {avg_reward:.2f}")
        print(f"  Train Success Rate: {avg_train_success:.2%}")
        print(f"  Eval Success Rate: {avg_eval_success:.2%}")
        print(f"  Buffer Size: {len(agent.replay_buffer)}")
        
        if log_wandb:
            wandb.log({
                "epoch": epoch,
                "avg_reward": avg_reward,
                "train_success_rate": avg_train_success,
                "eval_success_rate": avg_eval_success,
                "buffer_size": len(agent.replay_buffer)
            })
        
        # Save model
        if (epoch + 1) % 20 == 0:
            save_dir = Path("checkpoints")
            save_dir.mkdir(exist_ok=True)
            agent.save(save_dir / f"her_ddpg_epoch_{epoch + 1}.pt")
    
    env.close()
    eval_env.close()
    
    return agent

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="FetchReach-v2")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--strategy", type=str, default="future", 
                       choices=['final', 'future', 'episode', 'random'])
    parser.add_argument("--n-goals", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb", action="store_true")
    
    args = parser.parse_args()
    
    train_her_ddpg(
        env_name=args.env,
        num_epochs=args.epochs,
        goal_selection_strategy=args.strategy,
        n_sampled_goal=args.n_goals,
        seed=args.seed,
        log_wandb=args.wandb
    )
