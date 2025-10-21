import numpy as np
import torch
from multiprocessing import Process, Pipe
from typing import Callable, List
import gymnasium as gym

def worker(remote, parent_remote, env_fn):
    """
    Worker process for parallel environment execution.
    
    Args:
        remote: Worker side of the pipe
        parent_remote: Parent side of the pipe
        env_fn: Function that creates the environment
    """
    parent_remote.close()
    env = env_fn()
    
    try:
        while True:
            cmd, data = remote.recv()
            
            if cmd == 'step':
                obs, reward, terminated, truncated, info = env.step(data)
                if terminated or truncated:
                    # Auto-reset on episode end
                    final_obs = obs
                    final_info = info
                    obs, reset_info = env.reset()
                    final_info['final_observation'] = final_obs
                    final_info['_final_observation'] = True
                    remote.send((obs, reward, terminated, truncated, final_info))
                else:
                    remote.send((obs, reward, terminated, truncated, info))
                    
            elif cmd == 'reset':
                obs, info = env.reset(seed=data)
                remote.send((obs, info))
                
            elif cmd == 'close':
                remote.close()
                break
                
            elif cmd == 'get_spaces':
                remote.send((env.observation_space, env.action_space))
                
            else:
                raise NotImplementedError(f"Command {cmd} not implemented")
                
    except KeyboardInterrupt:
        print(f'Worker KeyboardInterrupt')
    finally:
        env.close()

class ParallelEnvWrapper:
    """
    Vectorized environment wrapper for parallel episode collection.
    Uses multiprocessing to run multiple environments simultaneously.
    """
    def __init__(self, env_fns: List[Callable[[], gym.Env]]):
        """
        Args:
            env_fns: List of functions that create environments
        """
        self.waiting = False
        self.closed = False
        self.num_envs = len(env_fns)
        
        # Create pipes for communication
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(self.num_envs)])
        
        # Start worker processes
        self.processes = []
        for work_remote, remote, env_fn in zip(self.work_remotes, self.remotes, env_fns):
            process = Process(
                target=worker,
                args=(work_remote, remote, env_fn),
                daemon=True
            )
            process.start()
            self.processes.append(process)
            work_remote.close()
        
        # Get observation and action spaces
        self.remotes[0].send(('get_spaces', None))
        self.observation_space, self.action_space = self.remotes[0].recv()
    
    def reset(self, seeds=None):
        """
        Reset all environments.
        
        Args:
            seeds: List of seeds for each environment
            
        Returns:
            observations: List of initial observations
            infos: List of info dicts
        """
        if seeds is None:
            seeds = [None] * self.num_envs
            
        for remote, seed in zip(self.remotes, seeds):
            remote.send(('reset', seed))
        
        results = [remote.recv() for remote in self.remotes]
        obs, infos = zip(*results)
        
        return list(obs), list(infos)
    
    def step_async(self, actions):
        """
        Send actions to all environments asynchronously.
        
        Args:
            actions: List of actions for each environment
        """
        for remote, action in zip(self.remotes, actions):
            remote.send(('step', action))
        self.waiting = True
    
    def step_wait(self):
        """
        Wait for all environments to complete their steps.
        
        Returns:
            observations: List of observations
            rewards: List of rewards
            dones: List of done flags
            truncateds: List of truncated flags
            infos: List of info dicts
        """
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        
        obs, rewards, dones, truncateds, infos = zip(*results)
        
        return list(obs), list(rewards), list(dones), list(truncateds), list(infos)
    
    def step(self, actions):
        """
        Step all environments synchronously.
        
        Args:
            actions: List of actions for each environment
            
        Returns:
            Tuple of (observations, rewards, dones, truncateds, infos)
        """
        self.step_async(actions)
        return self.step_wait()
    
    def close(self):
        """Close all environments and worker processes."""
        if self.closed:
            return
        
        if self.waiting:
            [remote.recv() for remote in self.remotes]
        
        for remote in self.remotes:
            remote.send(('close', None))
        
        for process in self.processes:
            process.join()
        
        self.closed = True
    
    def __del__(self):
        if not self.closed:
            self.close()
