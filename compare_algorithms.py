import argparse
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime
from pathlib import Path
import time, json, logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Import from train.py
from train import collect_parallel_episodes, extract_goal_from_obs, compute_reward
from her_ddpg.her_ddpg import HER_DDPG
from her_ddpg.environments.bit_flip_env import BitFlipEnv
from her_ddpg.environments.parallel_env import ParallelEnvWrapper

def log_progress(log_path, algo_name, n_bits, epoch, success_rate):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log_data = []
    if os.path.exists(log_path):
        with open(log_path, 'r') as f:
            try:
                log_data = json.load(f)
            except json.JSONDecodeError:
                log_data = []
    existing_records = {(entry['algo'], entry['n_bits'], entry['epoch']) for entry in log_data}
    if (algo_name, n_bits, epoch) not in existing_records:
        log_data.append({
            "timestamp": datetime.now().isoformat(),
            "algo": algo_name,
            "n_bits": n_bits,
            "epoch": epoch,
            "success_rate": success_rate
        })
        with open(log_path, 'w') as f:
            json.dump(log_data, f, indent=4)


def check_logged(log_path, algo_name, n_bits):
    if not os.path.exists(log_path):
        return set()
    try:
        with open(log_path, 'r') as f:
            data = json.load(f)
        return any(entry['algo'] == algo_name and entry['n_bits'] == n_bits for entry in data)
    except Exception:
        return set()



def train_bitflip(n_bits, epochs=50, num_parallel=8, batch_size=256, 
                  num_cycles=20, num_episodes_per_cycle=16, 
                  num_updates_per_cycle=40, max_episode_steps=50,
                  use_her=True, n_sampled_goal=4, goal_selection_strategy='future',
                  hidden_dim=256, actor_lr=1e-3, critic_lr=1e-3, 
                  gamma=0.98, tau=0.005, buffer_size=100000,
                  noise_scale=0.05, seed=0):
    """
    Train HER-DDPG or vanilla DDPG on BitFlip environment.
    
    Args:
        n_bits: Number of bits for BitFlip environment
        epochs: Number of training epochs
        num_parallel: Number of parallel environments
        batch_size: Batch size for training
        num_cycles: Number of cycles per epoch
        num_episodes_per_cycle: Episodes to collect per cycle
        num_updates_per_cycle: Network updates per cycle
        max_episode_steps: Maximum steps per episode
        use_her: Whether to use HER (True) or vanilla DDPG (False)
        n_sampled_goal: Number of additional goals to sample with HER
        goal_selection_strategy: HER goal selection strategy
        hidden_dim: Hidden layer dimension
        actor_lr: Actor learning rate
        critic_lr: Critic learning rate
        gamma: Discount factor
        tau: Soft update parameter
        buffer_size: Replay buffer size
        noise_scale: Exploration noise scale
        seed: Random seed
    
    Returns:
        final_success_rate: Success rate at the end of training
    """
    # Set random seeds
    np.random.seed(seed)
    
    print(f"\n{'='*60}")
    print(f"Training {'HER-DDPG' if use_her else 'Vanilla DDPG'} on BitFlip-{n_bits}")
    print(f"{'='*60}\n")
    
    # Setup parallel environments
    env_fns = [lambda: BitFlipEnv(n_bits) for _ in range(num_parallel)]
    parallel_envs = ParallelEnvWrapper(env_fns)
    
    # Get dimensions
    state_dim = n_bits
    goal_dim = n_bits
    action_dim = n_bits
    max_action = 2.0  # Match environment's action space bounds
    
    print(f"Environment Info:")
    print(f"  Number of bits: {n_bits}")
    print(f"  State dimension: {state_dim}")
    print(f"  Goal dimension: {goal_dim}")
    print(f"  Action dimension: {action_dim}")
    print(f"  Parallel environments: {num_parallel}\n")
    
    # Initialize agent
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
        n_sampled_goal=n_sampled_goal if use_her else 0,  # Set to 0 for vanilla DDPG
        goal_selection_strategy=goal_selection_strategy if use_her else 'final',
        reward_func=lambda ag, dg: 0.0 if np.array_equal(ag.astype(np.int8), dg.astype(np.int8)) else -1.0
    )
    
    print("Agent initialized!\n")
    print(f"Starting training for {epochs} epochs...\n")
    
    # Training loop
    total_steps = 0
    best_success_rate = 0.0
    final_success_rate = 0.0
    algo_name = 'HER-DDPG' if use_her else 'Vanilla DDPG'
    log_path = f'logs/bitflip_{n_bits}_{algo_name}_progress.json'
        
    for epoch in range(epochs):

        epoch_start = time.time()
        epoch_rewards = []
        epoch_successes = []
        epoch_critic_losses = []
        epoch_actor_losses = []
        
        for cycle in range(num_cycles):
            # Collect episodes
            cycle_rewards, cycle_successes = collect_parallel_episodes(
                agent=agent,
                parallel_envs=parallel_envs,
                num_episodes=num_episodes_per_cycle,
                max_episode_steps=max_episode_steps,
                compute_reward_fn=lambda ag, dg: 0.0 if np.array_equal(ag, dg) else -1.0,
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
        
        # Compute metrics
        avg_train_reward = np.mean(epoch_rewards)
        avg_train_success = np.mean(epoch_successes)
        avg_critic_loss = np.mean(epoch_critic_losses) if epoch_critic_losses else 0.0
        avg_actor_loss = np.mean(epoch_actor_losses) if epoch_actor_losses else 0.0
        
        final_success_rate = avg_train_success
        best_success_rate = max(best_success_rate, avg_train_success)
        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"  Avg Reward: {avg_train_reward:.2f}")
        print(f"  Success Rate: {avg_train_success:.2%}")
        print(f"  Best Success Rate: {best_success_rate:.2%}")
        print(f"  Critic Loss: {avg_critic_loss:.4f}")
        print(f"  Actor Loss: {avg_actor_loss:.4f}")
        logging.info(f"Epoch {epoch+1}/{epochs} completed in {epoch_time:.2f} seconds.")
        log_progress(log_path, algo_name, n_bits,epoch, float(avg_train_success))
        print()

        # os.makedirs(save_dir, exist_ok=True)
        # checkpoint_path = os.path.join(progress_save_dir, "checkpoint.json") 

    
    # Cleanup
    parallel_envs.close()
    
    print(f"Training complete! Final success rate: {final_success_rate:.2%}")
    print(f"Best success rate: {best_success_rate:.2%}\n")
    
    return final_success_rate


def run_experiment(n_bits_range, epochs=50, num_parallel=4, batch_size=256, 
                   num_cycles=50, use_her=True, hidden_dim=256, seed=0):
    """Run experiment for a range of bits with or without HER."""
    success_rates = []
    algo_name = 'HER-DDPG' if use_her else 'Vanilla DDPG'

    
    
    
    for n_bits in n_bits_range:
        print(f"\n{'#'*80}\nStarting experiment for BitFlip-{n_bits} with {algo_name}\n{'#'*80}\n")
        print("Check logged results...",check_logged(log_path = f'logs/bitflip_{n_bits}_{algo_name}_progress.json', algo_name=algo_name, n_bits=n_bits))
        if check_logged(log_path = f'logs/bitflip_{n_bits}_{algo_name}_progress.json', algo_name=algo_name, n_bits=n_bits):
            print(f"\nSkipping BitFlip-{n_bits} as results already logged for {algo_name}.\n")
            with open(f'logs/bitflip_{n_bits}_{algo_name}_progress.json', 'r') as f:
                data = json.load(f)
            final_success_rate = max(entry['success_rate'] for entry in data if entry['algo'] == algo_name and entry['n_bits'] == n_bits)
            success_rates.append(final_success_rate)
            continue

        final_success_rate = train_bitflip(
            n_bits=n_bits,
            epochs=epochs,
            num_parallel=num_parallel,
            batch_size=batch_size,
            num_cycles=num_cycles,
            use_her=use_her,
            hidden_dim=hidden_dim,
            seed=seed
        )
        success_rates.append(final_success_rate)
    
    return success_rates


def plot_comparison(n_bits_range, her_results, ddpg_results, save_dir='plots'):
    """Plot comparison between HER-DDPG and vanilla DDPG."""
    plt.figure(figsize=(10, 6))
    plt.plot(n_bits_range, her_results, 'b-o', label='HER-DDPG', linewidth=2, markersize=8)
    plt.plot(n_bits_range, ddpg_results, 'r-o', label='Vanilla DDPG', linewidth=2, markersize=8)
    plt.xlabel('Number of Bits', fontsize=12)
    plt.ylabel('Success Rate', fontsize=12)
    plt.title('HER-DDPG vs Vanilla DDPG on BitFlip Environment', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 1.05])
    
    # Save plot
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_path = os.path.join(save_dir, f'bitflip_comparison_{timestamp}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nPlot saved to {save_path}")
    
    # Print results table
    print("\n" + "="*60)
    print("Results Summary")
    print("="*60)
    print(f"{'Bits':<10} {'HER-DDPG':<20} {'Vanilla DDPG':<20}")
    print("-"*60)
    for n_bits, her_rate, ddpg_rate in zip(n_bits_range, her_results, ddpg_results):
        print(f"{n_bits:<10} {her_rate:.2%}{'':<15} {ddpg_rate:.2%}")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description='Run BitFlip experiments comparing HER-DDPG vs Vanilla DDPG')
    
    # Experiment range
    parser.add_argument('--min-bits', type=int, default=5, 
                       help='Minimum number of bits to test')
    parser.add_argument('--max-bits', type=int, default=30, 
                       help='Maximum number of bits to test')
    parser.add_argument('--step', type=int, default=5, 
                       help='Step size for bits range')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=50, 
                       help='Number of epochs per experiment')
    parser.add_argument('--num-parallel', type=int, default=4, 
                       help='Number of parallel environments')
    parser.add_argument('--batch-size', type=int, default=256, 
                       help='Batch size for training')
    parser.add_argument('--num-cycles', type=int, default=50,
                       help='Number of cycles per epoch')
    
    # Network architecture
    parser.add_argument('--hidden-dim', type=int, default=256,
                       help='Hidden layer dimension')
    parser.add_argument('--num-layers', type=int, default=2,
                       help='Number of hidden layers (1, 2, or 3)')
    
    # Other
    parser.add_argument('--seed', type=int, default=0,
                       help='Random seed')
    parser.add_argument('--save-dir', type=str, default='plots',
                       help='Directory to save plots')
    
    args = parser.parse_args()
    
    # Create bit range
    n_bits_range = list(range(args.min_bits, args.max_bits + 1, args.step))
    
    print("\n" + "="*60)
    print("BitFlip Experiment: HER-DDPG vs Vanilla DDPG")
    print("="*60)
    print(f"Bit range: {n_bits_range}")
    print(f"Epochs per experiment: {args.epochs}")
    print(f"Parallel environments: {args.num_parallel}")
    print(f"Batch size: {args.batch_size}")
    print(f"Cycles per epoch: {args.num_cycles}")
    print(f"Hidden dimension: {args.hidden_dim}")
    print("="*60 + "\n")
    
    # Run experiments with HER
    print("\n" + "="*60)
    print("Running experiments WITH HER")
    print("="*60)
    her_results = run_experiment(
        n_bits_range,
        epochs=args.epochs,
        num_parallel=args.num_parallel,
        batch_size=args.batch_size,
        num_cycles=args.num_cycles,
        use_her=True,
        hidden_dim=args.hidden_dim,
        seed=args.seed
    )
    
    # Run experiments without HER (vanilla DDPG)
    print("\n" + "="*60)
    print("Running experiments WITHOUT HER (Vanilla DDPG)")
    print("="*60)
    ddpg_results = run_experiment(
        n_bits_range,
        epochs=args.epochs,
        num_parallel=args.num_parallel,
        batch_size=args.batch_size,
        num_cycles=args.num_cycles,
        use_her=False,
        hidden_dim=args.hidden_dim,
        seed=args.seed
    )
    
    # Plot and display results
    plot_comparison(n_bits_range, her_results, ddpg_results, save_dir=args.save_dir)
    
    print("\nExperiment complete!")


if __name__ == "__main__":
    main()