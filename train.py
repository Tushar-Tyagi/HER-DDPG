import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
from pathlib import Path
import argparse
from tqdm import tqdm
import wandb
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

from her_ddpg.her_ddpg import HER_DDPG
from her_ddpg.environments.parallel_env import ParallelEnvWrapper

def compute_reward(achieved_goal, desired_goal, threshold=0.05):
    """
    Compute sparse binary reward.
    Returns 0 if goal is achieved, -1 otherwise.
    
    Args:
        achieved_goal: The goal achieved by the agent
        desired_goal: The desired goal
        threshold: Distance threshold for success
        
    Returns:
        reward: 0.0 if successful, -1.0 otherwise
    """
    distance = np.linalg.norm(achieved_goal - desired_goal)
    return 0.0 if distance < threshold else -1.0

def extract_goal_from_obs(observation):
    """
    Extract achieved goal and desired goal from observation dict.
    Modify this based on your environment's observation structure.
    
    Args:
        observation: Environment observation (dict or array)
        
    Returns:
        state: State observation
        achieved_goal: Currently achieved goal
        desired_goal: Target goal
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

def collect_parallel_episodes(
    agent,
    parallel_envs,
    num_episodes,
    max_episode_steps,
    compute_reward_fn,
    extract_goal_fn,
    noise_scale=0.1,
    use_her=False
):
    """
    Collect episodes in parallel across multiple environments.
    
    Args:
        agent: HER-DDPG agent
        parallel_envs: ParallelEnvWrapper instance
        num_episodes: Total number of episodes to collect
        max_episode_steps: Max steps per episode
        compute_reward_fn: Function to compute sparse reward
        extract_goal_fn: Function to extract state, achieved_goal, desired_goal
        noise_scale: Exploration noise scale
        use_her: Whether to use HER or vanilla DDPG
        
    Returns:
        collected_rewards: List of episode rewards
        collected_successes: List of success flags
    """
    num_envs = parallel_envs.num_envs
    episodes_per_env = num_episodes // num_envs
    
    collected_rewards = []
    collected_successes = []
    
    for batch in range(episodes_per_env):
        # Reset all environments
        obs_list, info_list = parallel_envs.reset()
        
        # Extract initial states and goals
        states = []
        desired_goals = []
        achieved_goals = []
        
        for obs in obs_list:
            state, achieved_goal, desired_goal = extract_goal_fn(obs)
            states.append(state)
            achieved_goals.append(achieved_goal)
            desired_goals.append(desired_goal)
        
        episode_rewards = [0] * num_envs
        dones = [False] * num_envs
        steps = [0] * num_envs
        
        # Store transitions for each environment
        env_buffers = [[] for _ in range(num_envs)]
        
        while not all(dones):
            # Select actions for all environments
            actions = []
            for i in range(num_envs):
                if not dones[i]:
                    action = agent.select_action(states[i], desired_goals[i], noise_scale)
                    actions.append(action)
                else:
                    # Send dummy action for completed environments
                    actions.append(np.zeros(agent.action_dim))
            
            # Step all environments in parallel
            next_obs_list, rewards_list, term_list, trunc_list, info_list = parallel_envs.step(actions)
            
            # Process results for each environment
            for i in range(num_envs):
                if dones[i]:
                    continue
                
                # Extract next state and achieved goal
                next_state, next_achieved_goal, _ = extract_goal_fn(next_obs_list[i])
                
                # Recompute reward using sparse reward function
                reward = compute_reward_fn(next_achieved_goal, desired_goals[i])
                
                # Store transition in environment-specific buffer
                env_buffers[i].append({
                    'state': states[i],
                    'action': actions[i],
                    'next_state': next_state,
                    'reward': reward,
                    'done': term_list[i] or trunc_list[i],
                    'desired_goal': desired_goals[i],
                    'achieved_goal': achieved_goals[i],
                    'next_achieved_goal': next_achieved_goal
                })
                
                # Update for next step
                states[i] = next_state
                achieved_goals[i] = next_achieved_goal
                episode_rewards[i] += reward
                steps[i] += 1
                
                # Check if episode is done
                if term_list[i] or trunc_list[i] or steps[i] >= max_episode_steps:
                    dones[i] = True
                    collected_rewards.append(episode_rewards[i])
                    
                    # Extract success info
                    success = info_list[i].get('is_success', episode_rewards[i] > -max_episode_steps)
                    collected_successes.append(float(success))
        
        # Store all collected transitions in replay buffer
        for env_buffer in env_buffers:
            for transition in env_buffer:
                agent.replay_buffer.store_transition(
                    transition['state'],
                    transition['action'],
                    transition['next_state'],
                    transition['reward'],
                    transition['done'],
                    transition['desired_goal'],
                    transition['achieved_goal'],
                    transition['next_achieved_goal']
                )
            # Store episode with HER
            agent.replay_buffer.store_episode()
    
    return collected_rewards, collected_successes

def train_her_ddpg(
    env_name='FetchPush-v4',
    num_epochs=200,
    num_cycles=50,
    num_episodes_per_cycle=16,
    num_updates_per_cycle=40,
    max_episode_steps=50,
    goal_selection_strategy='future',
    n_sampled_goal=4,
    num_parallel_envs=4,
    actor_lr=1e-3,
    critic_lr=1e-3,
    gamma=0.98,
    tau=0.005,
    buffer_size=1_000_000,
    batch_size=256,
    hidden_dim=256,
    noise_scale=0.05,
    seed=0,
    log_wandb=False,
    save_freq=20,
    eval_freq=1,
    num_eval_episodes=10,
    use_her=True
):
    """
    Main training loop for HER-DDPG with parallel environment collection.
    
    Args:
        env_name: Gymnasium environment name
        num_epochs: Number of training epochs
        num_cycles: Number of cycles per epoch
        num_episodes_per_cycle: Episodes to collect per cycle
        num_updates_per_cycle: Network updates per cycle
        max_episode_steps: Maximum steps per episode
        goal_selection_strategy: HER goal selection strategy ('future', 'final', 'episode', 'random')
        n_sampled_goal: Number of additional goals to sample with HER
        num_parallel_envs: Number of parallel environments for collection
        actor_lr: Actor learning rate
        critic_lr: Critic learning rate
        gamma: Discount factor
        tau: Soft update parameter
        buffer_size: Replay buffer size
        batch_size: Minibatch size
        hidden_dim: Hidden layer dimension
        noise_scale: Exploration noise scale
        seed: Random seed
        log_wandb: Whether to log to Weights & Biases
        save_freq: Frequency of model checkpointing (epochs)
        eval_freq: Frequency of evaluation (epochs)
        num_eval_episodes: Number of episodes for evaluation
    
    Returns:
        agent: Trained HER-DDPG agent
    """
    # Set random seeds
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    print(f"\n{'='*60}")
    print(f"Training HER-DDPG on {env_name}")
    print(f"{'='*60}\n")
    
    # Initialize single environment for getting dimensions and evaluation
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
    
    print(f"Environment Info:")
    print(f"  State dimension: {state_dim}")
    print(f"  Goal dimension: {goal_dim}")
    print(f"  Action dimension: {action_dim}")
    print(f"  Max action: {max_action}")
    print(f"  Parallel environments: {num_parallel_envs}\n")
    
    env.close()
    
    # Initialize parallel environments for training
    print(f"Initializing {num_parallel_envs} parallel environments...")
    env_fns = [lambda: gym.make(env_name) for _ in range(num_parallel_envs)]
    parallel_envs = ParallelEnvWrapper(env_fns)
    print("Parallel environments initialized!\n")
    
    # Initialize agent
    print("Initializing HER-DDPG agent...")
    agent = HER_DDPG(
        state_dim=state_dim,
        action_dim=action_dim,
        goal_dim=goal_dim,
        max_action=max_action,
        hidden_dim=hidden_dim,
        actor_lr=actor_lr,
        critic_lr=critic_lr,
        gamma=gamma,
        tau=tau,
        buffer_size=buffer_size,
        batch_size=batch_size,
        n_sampled_goal=n_sampled_goal,
        goal_selection_strategy=goal_selection_strategy,
        reward_func=compute_reward
    )
    print("Agent initialized!\n")
    
    # Initialize logging
    # Create TensorBoard writer
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    tensorboard_dir = Path("runs") / f"her_ddpg_{env_name}_{timestamp}"
    writer = SummaryWriter(tensorboard_dir)
    print(f"TensorBoard logging enabled! Directory: {tensorboard_dir}\n")
    
    # Log hyperparameters to TensorBoard
    hparams = {
        "env_name": env_name,
        "num_epochs": num_epochs,
        "num_cycles": num_cycles,
        "num_episodes_per_cycle": num_episodes_per_cycle,
        "num_updates_per_cycle": num_updates_per_cycle,
        "max_episode_steps": max_episode_steps,
        "goal_selection_strategy": goal_selection_strategy,
        "n_sampled_goal": n_sampled_goal,
        "num_parallel_envs": num_parallel_envs,
        "actor_lr": actor_lr,
        "critic_lr": critic_lr,
        "gamma": gamma,
        "tau": tau,
        "buffer_size": buffer_size,
        "batch_size": batch_size,
        "hidden_dim": hidden_dim,
        "noise_scale": noise_scale,
        "seed": seed
    }
    writer.add_hparams(hparams, {})
    
    if log_wandb:
        wandb.init(
            project="her-ddpg",
            config=hparams
        )
        print("Weights & Biases logging enabled!\n")
    
    # Create checkpoint directory
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # Create directory if it doesn't exist
    checkpoint_dir = Path("checkpoints") / f"her_ddpg_{env_name}" / timestamp

    # Create all parent directories if they don't exist
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Training loop
    print(f"{'='*60}")
    print(f"Starting training...")
    print(f"{'='*60}\n")
    
    total_steps = 0
    best_success_rate = 0.0
    
    for epoch in range(num_epochs):
        epoch_rewards = []
        epoch_successes = []
        epoch_critic_losses = []
        epoch_actor_losses = []
        
        # Training cycles
        for cycle in range(num_cycles):
            # Collect episodes in parallel
            cycle_rewards, cycle_successes = collect_parallel_episodes(
                agent=agent,
                parallel_envs=parallel_envs,
                num_episodes=num_episodes_per_cycle,
                max_episode_steps=max_episode_steps,
                compute_reward_fn=compute_reward,
                extract_goal_fn=extract_goal_from_obs,
                noise_scale=noise_scale,
                use_her=use_her
            )
            
            epoch_rewards.extend(cycle_rewards)
            epoch_successes.extend(cycle_successes)
            total_steps += num_episodes_per_cycle * max_episode_steps
            
            # Update agent
            for _ in range(num_updates_per_cycle):
                critic_loss, actor_loss = agent.update()
                if critic_loss is not None:
                    epoch_critic_losses.append(critic_loss)
                    epoch_actor_losses.append(actor_loss)
        
        # Compute training metrics
        avg_train_reward = np.mean(epoch_rewards)
        avg_train_success = np.mean(epoch_successes)
        avg_critic_loss = np.mean(epoch_critic_losses) if epoch_critic_losses else 0.0
        avg_actor_loss = np.mean(epoch_actor_losses) if epoch_actor_losses else 0.0
        
        # Evaluation
        eval_metrics = {}
        if (epoch + 1) % eval_freq == 0:
            eval_successes = []
            eval_rewards = []
            
            for _ in range(num_eval_episodes):
                obs, info = eval_env.reset()
                state, _, desired_goal = extract_goal_from_obs(obs)
                
                episode_reward = 0
                done = False
                truncated = False
                step = 0
                
                while not (done or truncated) and step < max_episode_steps:
                    action = agent.select_action(state, desired_goal, evaluate=True)
                    obs, reward, done, truncated, info = eval_env.step(action)
                    state, _, _ = extract_goal_from_obs(obs)
                    episode_reward += reward
                    step += 1
                
                success = info.get('is_success', False)
                eval_successes.append(float(success))
                eval_rewards.append(episode_reward)
            
            eval_metrics = {
                'eval_success_rate': np.mean(eval_successes),
                'eval_avg_reward': np.mean(eval_rewards),
                'eval_std_reward': np.std(eval_rewards)
            }
        
        # Logging
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print(f"  Train Avg Reward: {avg_train_reward:.2f}")
        print(f"  Train Success Rate: {avg_train_success:.2%}")
        if eval_metrics:
            print(f"  Eval Success Rate: {eval_metrics['eval_success_rate']:.2%}")
            print(f"  Eval Avg Reward: {eval_metrics['eval_avg_reward']:.2f} ± {eval_metrics['eval_std_reward']:.2f}")
        print(f"  Critic Loss: {avg_critic_loss:.4f}")
        print(f"  Actor Loss: {avg_actor_loss:.4f}")
        print(f"  Buffer Size: {len(agent.replay_buffer)}")
        print(f"  Total Steps: {total_steps}")
        print()
        
        if log_wandb:
            log_dict = {
                "epoch": epoch + 1,
                "train/avg_reward": avg_train_reward,
                "train/success_rate": avg_train_success,
                "train/critic_loss": avg_critic_loss,
                "train/actor_loss": avg_actor_loss,
                "buffer_size": len(agent.replay_buffer),
                "total_steps": total_steps
            }
            
            if eval_metrics:
                log_dict.update({
                    "eval/success_rate": eval_metrics['eval_success_rate'],
                    "eval/avg_reward": eval_metrics['eval_avg_reward'],
                    "eval/std_reward": eval_metrics['eval_std_reward']
                })
            
            wandb.log(log_dict)
        
        # Save model checkpoint
        if (epoch + 1) % save_freq == 0:
            checkpoint_path = checkpoint_dir / f"her_ddpg_epoch_{epoch + 1}.pt"
            agent.save(checkpoint_path)
            print(f"  ✓ Model saved to {checkpoint_path}\n")
            
            # Save best model
            if eval_metrics and eval_metrics['eval_success_rate'] > best_success_rate:
                best_success_rate = eval_metrics['eval_success_rate']
                best_model_path = checkpoint_dir / "her_ddpg_best.pt"
                agent.save(best_model_path)
                print(f"  ✓ New best model saved! Success rate: {best_success_rate:.2%}\n")
    
    # Final save
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    final_model_path = checkpoint_dir / f"her_ddpg_final_{timestamp}.pt"

    agent.save(final_model_path)
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Final model saved to {final_model_path}")
    print(f"Best success rate: {best_success_rate:.2%}")
    print(f"{'='*60}\n")
    
    # Cleanup
    parallel_envs.close()
    eval_env.close()
    
    if log_wandb:
        wandb.finish()
    
    return agent

def main():
    parser = argparse.ArgumentParser(description='Train HER-DDPG Agent')

    # Environment arguments
    parser.add_argument('--env', type=str, default='FetchPush-v4',
                       help='Gymnasium environment name or "BitFlip" for bit-flipping')
    parser.add_argument('--seed', type=int, default=0,
                       help='Random seed')

    # Bit-flip specific arguments
    parser.add_argument('--bitflip', action='store_true',
                       help='Use BitFlip environment')
    parser.add_argument('--n-bits', type=int, default=10,
                       help='Number of bits for BitFlip environment')

    # Training arguments
    parser.add_argument('--epochs', type=int, default=200,
                       help='Number of training epochs')
    parser.add_argument('--cycles', type=int, default=50,
                       help='Number of cycles per epoch')
    parser.add_argument('--episodes-per-cycle', type=int, default=16,
                       help='Episodes to collect per cycle')
    parser.add_argument('--updates-per-cycle', type=int, default=40,
                       help='Network updates per cycle')
    parser.add_argument('--max-steps', type=int, default=50,
                       help='Maximum steps per episode')

    # HER arguments
    parser.add_argument('--strategy', type=str, default='future',
                       choices=['final', 'future', 'episode', 'random'],
                       help='HER goal selection strategy')
    parser.add_argument('--n-goals', type=int, default=4,
                       help='Number of additional goals to sample with HER')

    # Parallel collection arguments
    parser.add_argument('--num-parallel', type=int, default=4,
                       help='Number of parallel environments')

    # Network arguments
    parser.add_argument('--actor-lr', type=float, default=1e-3,
                       help='Actor learning rate')
    parser.add_argument('--critic-lr', type=float, default=1e-3,
                       help='Critic learning rate')
    parser.add_argument('--hidden-dim', type=int, default=256,
                       help='Hidden layer dimension')
    parser.add_argument('--gamma', type=float, default=0.98,
                       help='Discount factor')
    parser.add_argument('--tau', type=float, default=0.005,
                       help='Soft update parameter')

    # Replay buffer arguments
    parser.add_argument('--buffer-size', type=int, default=1_000_000,
                       help='Replay buffer size')
    parser.add_argument('--batch-size', type=int, default=256,
                       help='Minibatch size')

    # Exploration arguments
    parser.add_argument('--noise-scale', type=float, default=0.05,
                       help='Exploration noise scale')

    # Logging arguments
    parser.add_argument('--wandb', action='store_true',
                       help='Enable Weights & Biases logging')
    parser.add_argument('--save-freq', type=int, default=20,
                       help='Model checkpoint frequency (epochs)')
    parser.add_argument('--eval-freq', type=int, default=1,
                       help='Evaluation frequency (epochs)')
    parser.add_argument('--num-eval-episodes', type=int, default=10,
                       help='Number of evaluation episodes')

    args = parser.parse_args()

    if args.bitflip or args.env.lower() == 'bitflip':
        # Bit-flip experiment
        from her_ddpg.environments.bit_flip_env import BitFlipEnv
        def bitflip_train_her_ddpg(n_bits, **kwargs):
            # Setup BitFlipEnv for parallel training
            env_fns = [lambda: BitFlipEnv(n_bits) for _ in range(kwargs.get('num_parallel_envs', 4))]
            parallel_envs = ParallelEnvWrapper(env_fns)
            # Get dimensions
            state_dim = n_bits
            goal_dim = n_bits
            action_dim = n_bits
            max_action = 2.0  # Match environment's action space bounds
            # Agent
            agent = HER_DDPG(
                state_dim=state_dim,
                action_dim=action_dim,
                goal_dim=goal_dim,
                max_action=max_action,
                hidden_dim=kwargs.get('hidden_dim', 256),
                actor_lr=kwargs.get('actor_lr', 1e-3),
                critic_lr=kwargs.get('critic_lr', 1e-3),
                gamma=kwargs.get('gamma', 0.98),
                tau=kwargs.get('tau', 0.005),
                buffer_size=kwargs.get('buffer_size', 1_000_000),
                batch_size=kwargs.get('batch_size', 256),
                n_sampled_goal=kwargs.get('n_sampled_goal', 4),
                goal_selection_strategy=kwargs.get('goal_selection_strategy', 'future'),
                reward_func=lambda ag, dg: float(np.array_equal(ag.astype(np.int8), dg.astype(np.int8)))
            )
            # Logging
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            tensorboard_dir = Path("runs") / f"her_ddpg_BitFlip_{n_bits}bits_{timestamp}"
            writer = SummaryWriter(tensorboard_dir)
            # Training loop (reuse collect_parallel_episodes)
            total_steps = 0
            best_success_rate = 0.0
            for epoch in range(kwargs.get('num_epochs', 200)):
                epoch_rewards = []
                epoch_successes = []
                epoch_critic_losses = []
                epoch_actor_losses = []
                for cycle in range(kwargs.get('num_cycles', 50)):
                    cycle_rewards, cycle_successes = collect_parallel_episodes(
                        agent=agent,
                        parallel_envs=parallel_envs,
                        num_episodes=kwargs.get('num_episodes_per_cycle', 16),
                        max_episode_steps=kwargs.get('max_episode_steps', 50),
                        compute_reward_fn=lambda ag, dg: 0.0 if np.array_equal(ag, dg) else -1.0,
                        extract_goal_fn=extract_goal_from_obs,
                        noise_scale=kwargs.get('noise_scale', 0.05)
                    )
                    epoch_rewards.extend(cycle_rewards)
                    epoch_successes.extend(cycle_successes)
                    total_steps += kwargs.get('num_episodes_per_cycle', 16) * kwargs.get('max_episode_steps', 50)
                    for _ in range(kwargs.get('num_updates_per_cycle', 40)):
                        critic_loss, actor_loss = agent.update()
                        if critic_loss is not None:
                            epoch_critic_losses.append(critic_loss)
                            epoch_actor_losses.append(actor_loss)
                avg_train_reward = np.mean(epoch_rewards)
                avg_train_success = np.mean(epoch_successes)
                avg_critic_loss = np.mean(epoch_critic_losses) if epoch_critic_losses else 0.0
                avg_actor_loss = np.mean(epoch_actor_losses) if epoch_actor_losses else 0.0
                print(f"Epoch {epoch + 1}/{kwargs.get('num_epochs', 200)} | Train Avg Reward: {avg_train_reward:.2f} | Success Rate: {avg_train_success:.2%}")
            parallel_envs.close()
            return agent

        # Train for a range of bit lengths if desired
        bit_lengths = [args.n_bits]
        # Example: run for multiple n if you want, e.g. bit_lengths = [10, 20, 30, 40, 50]
        for n_bits in bit_lengths:
            print(f"\nTraining BitFlipEnv with n_bits={n_bits}")
            bitflip_train_her_ddpg(
                n_bits=n_bits,
                num_epochs=args.epochs,
                num_cycles=args.cycles,
                num_episodes_per_cycle=args.episodes_per_cycle,
                num_updates_per_cycle=args.updates_per_cycle,
                max_episode_steps=args.max_steps,
                n_sampled_goal=args.n_goals,
                goal_selection_strategy=args.strategy,
                num_parallel_envs=args.num_parallel,
                actor_lr=args.actor_lr,
                critic_lr=args.critic_lr,
                gamma=args.gamma,
                tau=args.tau,
                buffer_size=args.buffer_size,
                batch_size=args.batch_size,
                hidden_dim=args.hidden_dim,
                noise_scale=args.noise_scale,
                seed=args.seed
            )
    else:
        agent = train_her_ddpg(
            env_name=args.env,
            num_epochs=args.epochs,
            num_cycles=args.cycles,
            num_episodes_per_cycle=args.episodes_per_cycle,
            num_updates_per_cycle=args.updates_per_cycle,
            max_episode_steps=args.max_steps,
            goal_selection_strategy=args.strategy,
            n_sampled_goal=args.n_goals,
            num_parallel_envs=args.num_parallel,
            actor_lr=args.actor_lr,
            critic_lr=args.critic_lr,
            gamma=args.gamma,
            tau=args.tau,
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
            hidden_dim=args.hidden_dim,
            noise_scale=args.noise_scale,
            seed=args.seed,
            log_wandb=args.wandb,
            save_freq=args.save_freq,
            eval_freq=args.eval_freq,
            num_eval_episodes=args.num_eval_episodes
        )

if __name__ == "__main__":
    main()
