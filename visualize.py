import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
import argparse
import os
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D
import imageio
from collections import deque
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import glob
from datetime import datetime

from her_ddpg.her_ddpg import HER_DDPG

def extract_goal_from_obs(observation):
    """Extract state, achieved goal, and desired goal from observation."""
    if isinstance(observation, dict):
        achieved_goal = observation.get('achieved_goal', observation['observation'])
        desired_goal = observation.get('desired_goal', observation['observation'])
        state = observation['observation']
    else:
        state = observation
        achieved_goal = observation
        desired_goal = observation
    
    return state, achieved_goal, desired_goal

def visualize_policy_realtime(
    agent,
    env_name='FetchReach-v2',
    num_episodes=5,
    max_steps=50,
    render_mode='human'
):
    """
    Visualize the learned policy in real-time using gymnasium's renderer.
    
    Args:
        agent: Trained HER-DDPG agent
        env_name: Environment name
        num_episodes: Number of episodes to visualize
        max_steps: Maximum steps per episode
        render_mode: 'human' for window, 'rgb_array' for frames
    """
    env = gym.make(env_name, render_mode=render_mode)
    
    episode_rewards = []
    episode_successes = []
    
    for episode in range(num_episodes):
        obs, info = env.reset()
        state, achieved_goal, desired_goal = extract_goal_from_obs(obs)
        
        episode_reward = 0
        step = 0
        done = False
        truncated = False
        
        print(f"\n{'='*50}")
        print(f"Episode {episode + 1}/{num_episodes}")
        print(f"Goal: {desired_goal}")
        print(f"{'='*50}")
        
        trajectory = []
        
        while not (done or truncated) and step < max_steps:
            # Select action (no exploration noise)
            action = agent.select_action(state, desired_goal, evaluate=True)
            
            # Step environment
            obs, reward, done, truncated, info = env.step(action)
            next_state, next_achieved_goal, _ = extract_goal_from_obs(obs)
            
            # Store trajectory
            trajectory.append({
                'state': state.copy(),
                'achieved_goal': achieved_goal.copy(),
                'desired_goal': desired_goal.copy(),
                'action': action.copy()
            })
            
            # Update
            state = next_state
            achieved_goal = next_achieved_goal
            episode_reward += reward
            step += 1
            
            # Print progress
            if step % 10 == 0:
                distance = np.linalg.norm(achieved_goal - desired_goal)
                print(f"Step {step}: Distance to goal = {distance:.4f}")
        
        success = info.get('is_success', False)
        episode_rewards.append(episode_reward)
        episode_successes.append(float(success))
        
        print(f"\nEpisode finished in {step} steps")
        print(f"Total Reward: {episode_reward:.2f}")
        print(f"Success: {'✓' if success else '✗'}")
        print(f"Final distance: {np.linalg.norm(achieved_goal - desired_goal):.4f}")
    
    env.close()
    
    print(f"\n{'='*50}")
    print(f"Summary over {num_episodes} episodes:")
    print(f"Average Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Success Rate: {np.mean(episode_successes):.2%}")
    print(f"{'='*50}")

def create_trajectory_animation(
    agent,
    env_name='FetchReach-v2',
    save_path='trajectory.gif',
    max_steps=50,
    fps=10
):
    """
    Create an animated visualization of the agent's trajectory in 3D space.
    
    Args:
        agent: Trained HER-DDPG agent
        env_name: Environment name
        save_path: Path to save the animation
        max_steps: Maximum steps per episode
        fps: Frames per second for animation
    """
    env = gym.make(env_name)
    obs, info = env.reset()
    state, achieved_goal, desired_goal = extract_goal_from_obs(obs)
    
    # Collect trajectory
    achieved_positions = [achieved_goal.copy()]
    actions_taken = []
    
    step = 0
    done = False
    truncated = False
    
    while not (done or truncated) and step < max_steps:
        action = agent.select_action(state, desired_goal, evaluate=True)
        obs, reward, done, truncated, info = env.step(action)
        next_state, next_achieved_goal, _ = extract_goal_from_obs(obs)
        
        achieved_positions.append(next_achieved_goal.copy())
        actions_taken.append(action)
        
        state = next_state
        step += 1
    
    env.close()
    
    # Create 3D animation
    achieved_positions = np.array(achieved_positions)
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot goal position
    ax.scatter(*desired_goal[:3], c='red', s=200, marker='*', 
               label='Goal', alpha=0.8, edgecolors='darkred', linewidths=2)
    
    # Initialize trajectory line
    line, = ax.plot([], [], [], 'b-', linewidth=2, label='Trajectory', alpha=0.7)
    point, = ax.plot([], [], [], 'go', markersize=10, label='Current Position')
    
    # Set labels and title
    ax.set_xlabel('X Position', fontsize=12)
    ax.set_ylabel('Y Position', fontsize=12)
    ax.set_zlabel('Z Position', fontsize=12)
    ax.set_title('HER-DDPG Policy Trajectory Visualization', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    
    # Set axis limits
    all_positions = np.vstack([achieved_positions[:, :3], desired_goal[:3]])
    margin = 0.1
    ax.set_xlim([all_positions[:, 0].min() - margin, all_positions[:, 0].max() + margin])
    ax.set_ylim([all_positions[:, 1].min() - margin, all_positions[:, 1].max() + margin])
    ax.set_zlim([all_positions[:, 2].min() - margin, all_positions[:, 2].max() + margin])
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    def update(frame):
        """Update function for animation."""
        # Update trajectory line
        line.set_data(achieved_positions[:frame+1, 0], achieved_positions[:frame+1, 1])
        line.set_3d_properties(achieved_positions[:frame+1, 2])
        
        # Update current position
        point.set_data([achieved_positions[frame, 0]], [achieved_positions[frame, 1]])
        point.set_3d_properties([achieved_positions[frame, 2]])
        
        # Add distance annotation
        distance = np.linalg.norm(achieved_positions[frame, :3] - desired_goal[:3])
        ax.set_title(
            f'Step {frame}/{len(achieved_positions)-1} | Distance to Goal: {distance:.4f}',
            fontsize=14,
            fontweight='bold'
        )
        
        return line, point
    
    # Create animation
    anim = FuncAnimation(fig, update, frames=len(achieved_positions), 
                        interval=1000//fps, blit=True, repeat=True)
    
    # Save animation
    writer = PillowWriter(fps=fps)
    anim.save(save_path, writer=writer)
    print(f"Animation saved to {save_path}")
    
    plt.close()

def plot_learning_curves(
    log_dir='runs',
    save_path='learning_curves.png'
):
    """
    Plot learning curves from TensorBoard logs.
    
    Args:
        log_dir: Directory containing TensorBoard logs
        save_path: Path to save the plot
    """
    # Find the most recent log directory
    log_dirs = glob.glob(f"{log_dir}/her_ddpg_*")
    if not log_dirs:
        print("No TensorBoard logs found!")
        return
    
    latest_log = max(log_dirs, key=os.path.getctime)
    print(f"Loading TensorBoard logs from: {latest_log}")
    
    # Load TensorBoard data
    event_acc = EventAccumulator(latest_log)
    event_acc.Reload()
    
    # Get available tags
    tags = event_acc.Tags()['scalars']
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Training Metrics\nFrom: {os.path.basename(latest_log)}', 
                fontsize=16, fontweight='bold')
    
    # Plot Success Rate
    if 'train/success_rate' in tags:
        success_events = event_acc.Scalars('train/success_rate')
        steps, values = zip(*[(e.step, e.value) for e in success_events])
        axes[0, 0].plot(steps, values, 'b-', linewidth=2, label='Train')
    
    if 'eval/success_rate' in tags:
        eval_events = event_acc.Scalars('eval/success_rate')
        steps, values = zip(*[(e.step, e.value) for e in eval_events])
        axes[0, 0].plot(steps, values, 'r--', linewidth=2, label='Eval')
    
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Success Rate', fontsize=12)
    axes[0, 0].set_title('Success Rate over Training', fontsize=14)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # Plot Average Reward
    if 'train/avg_reward' in tags:
        reward_events = event_acc.Scalars('train/avg_reward')
        steps, values = zip(*[(e.step, e.value) for e in reward_events])
        axes[0, 1].plot(steps, values, 'g-', linewidth=2, label='Train')
    
    if 'eval/avg_reward' in tags:
        eval_events = event_acc.Scalars('eval/avg_reward')
        steps, values = zip(*[(e.step, e.value) for e in eval_events])
        axes[0, 1].plot(steps, values, 'r--', linewidth=2, label='Eval')
    
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Average Reward', fontsize=12)
    axes[0, 1].set_title('Average Reward over Training', fontsize=14)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # Plot Critic Loss
    if 'train/critic_loss' in tags:
        critic_events = event_acc.Scalars('train/critic_loss')
        steps, values = zip(*[(e.step, e.value) for e in critic_events])
        axes[1, 0].plot(steps, values, 'r-', linewidth=2)
    
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('Critic Loss', fontsize=12)
    axes[1, 0].set_title('Critic Loss over Training', fontsize=14)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_yscale('log')
    
    # Plot Actor Loss
    if 'train/actor_loss' in tags:
        actor_events = event_acc.Scalars('train/actor_loss')
        steps, values = zip(*[(e.step, e.value) for e in actor_events])
        axes[1, 1].plot(steps, values, 'm-', linewidth=2)
    
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('Actor Loss', fontsize=12)
    axes[1, 1].set_title('Actor Loss over Training', fontsize=14)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Learning curves saved to {save_path}")
    plt.close()

def visualize_goal_distribution(
    agent,
    env_name='FetchReach-v2',
    num_goals=100,
    save_path='goal_distribution.png'
):
    """
    Visualize the distribution of achieved goals vs desired goals in 3D space.
    
    Args:
        agent: Trained HER-DDPG agent
        env_name: Environment name
        num_goals: Number of goals to sample
        save_path: Path to save the plot
    """
    env = gym.make(env_name)
    
    desired_goals = []
    achieved_goals = []
    successes = []
    
    for _ in range(num_goals):
        obs, info = env.reset()
        state, _, desired_goal = extract_goal_from_obs(obs)
        
        # Run episode
        step = 0
        done = False
        truncated = False
        
        while not (done or truncated) and step < 50:
            action = agent.select_action(state, desired_goal, evaluate=True)
            obs, reward, done, truncated, info = env.step(action)
            state, achieved_goal, _ = extract_goal_from_obs(obs)
            step += 1
        
        desired_goals.append(desired_goal[:3])
        achieved_goals.append(achieved_goal[:3])
        successes.append(info.get('is_success', False))
    
    env.close()
    
    desired_goals = np.array(desired_goals)
    achieved_goals = np.array(achieved_goals)
    successes = np.array(successes)
    
    # Create 3D scatter plot
    fig = plt.figure(figsize=(16, 7))
    
    # Plot 1: Desired vs Achieved Goals
    ax1 = fig.add_subplot(121, projection='3d')
    
    successful = achieved_goals[successes == 1]
    failed = achieved_goals[successes == 0]
    
    if len(successful) > 0:
        ax1.scatter(successful[:, 0], successful[:, 1], successful[:, 2], 
                   c='green', s=50, alpha=0.6, label='Success', edgecolors='darkgreen')
    if len(failed) > 0:
        ax1.scatter(failed[:, 0], failed[:, 1], failed[:, 2], 
                   c='red', s=50, alpha=0.6, label='Failed', edgecolors='darkred')
    
    ax1.scatter(desired_goals[:, 0], desired_goals[:, 1], desired_goals[:, 2], 
               c='blue', s=30, alpha=0.3, marker='x', label='Desired Goals')
    
    ax1.set_xlabel('X', fontsize=12)
    ax1.set_ylabel('Y', fontsize=12)
    ax1.set_zlabel('Z', fontsize=12)
    ax1.set_title('Achieved Goals (Success vs Failed)', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Distance Distribution
    ax2 = fig.add_subplot(122)
    
    distances = np.linalg.norm(achieved_goals - desired_goals, axis=1)
    
    ax2.hist(distances[successes == 1], bins=20, alpha=0.7, color='green', 
            label=f'Success (n={successes.sum()})', edgecolor='darkgreen')
    ax2.hist(distances[successes == 0], bins=20, alpha=0.7, color='red', 
            label=f'Failed (n={(1-successes).sum()})', edgecolor='darkred')
    
    ax2.axvline(0.05, color='black', linestyle='--', linewidth=2, label='Success Threshold')
    
    ax2.set_xlabel('Distance to Goal', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('Distance Distribution', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Goal distribution plot saved to {save_path}")
    print(f"Success Rate: {successes.mean():.2%}")
    print(f"Average Distance: {distances.mean():.4f} ± {distances.std():.4f}")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Visualize HER-DDPG Policy')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--env', type=str, default='FetchPush-v4', help='Environment name')
    parser.add_argument('--mode', type=str, default='realtime', 
                       choices=['realtime', 'trajectory', 'distribution', 'learning_curves', 'all'],
                       help='Visualization mode')
    parser.add_argument('--num-episodes', type=int, default=5, help='Number of episodes')
    parser.add_argument('--save-dir', type=str, default='visualizations', help='Directory to save outputs')
    
    args = parser.parse_args()
    
    # Create save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True)
    
    # Initialize environment to get dimensions
    env = gym.make(args.env)
    
    if isinstance(env.observation_space, gym.spaces.Dict):
        state_dim = env.observation_space['observation'].shape[0]
        goal_dim = env.observation_space['desired_goal'].shape[0]
    else:
        state_dim = env.observation_space.shape[0]
        goal_dim = state_dim
    
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    env.close()
    
    # Initialize agent
    print(f"Loading agent from {args.checkpoint}...")
    agent = HER_DDPG(
        state_dim=state_dim,
        action_dim=action_dim,
        goal_dim=goal_dim,
        max_action=max_action
    )
    agent.load(args.checkpoint)
    print("Agent loaded successfully!")
    
    # Run visualizations
    if args.mode == 'realtime' or args.mode == 'all':
        print("\n" + "="*50)
        print("Running real-time visualization...")
        print("="*50)
        visualize_policy_realtime(agent, args.env, args.num_episodes)
    
    if args.mode == 'trajectory' or args.mode == 'all':
        print("\n" + "="*50)
        print("Creating trajectory animation...")
        print("="*50)
        create_trajectory_animation(agent, args.env, save_dir / 'trajectory.gif')
    
    if args.mode == 'distribution' or args.mode == 'all':
        print("\n" + "="*50)
        print("Visualizing goal distribution...")
        print("="*50)
        visualize_goal_distribution(agent, args.env, save_path=save_dir / 'goal_distribution.png')
    
    if args.mode == 'learning_curves' or args.mode == 'all':
        print("\n" + "="*50)
        print("Plotting learning curves from TensorBoard logs...")
        print("="*50)
        plot_learning_curves(log_dir='runs', save_path=save_dir / 'learning_curves.png')
    
    print("\n" + "="*50)
    print("Visualization complete!")
    print("="*50)

if __name__ == "__main__":
    main()
