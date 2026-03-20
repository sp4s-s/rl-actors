import torch
import torch.nn.functional as F
import numpy as np
from collections import deque
from typing import List, Dict, Tuple, Optional
import random

class ReplayBuffer:
    """Optimized replay buffer for MuZero training with GPU support."""
    
    def __init__(self, capacity: int = 100000, num_unroll_steps: int = 5, td_steps: int = 10):
        self.capacity = capacity
        self.num_unroll_steps = num_unroll_steps
        self.td_steps = td_steps
        
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0
    
    def save(self, episode: Dict):
        """Save an episode to the buffer."""
        if len(self.buffer) < self.capacity:
            self.buffer.append(episode)
        else:
            self.buffer[self.position] = episode
        
        priority = len(episode.get('observations', [])) + abs(episode.get('total_reward', 0))
        self.priorities[self.position] = max(priority, 1.0)
        
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> List[Dict]:
        """Sample a batch of episodes with prioritized sampling."""
        if self.size == 0:
            return []
        
        probs = self.priorities[:self.size] / self.priorities[:self.size].sum()
        
        indices = np.random.choice(self.size, size=min(batch_size, self.size), 
                                   replace=False, p=probs)
        
        return [self.buffer[idx] for idx in indices]
    
    def sample_position(self, episode: Dict) -> int:
        """Sample a position within an episode for training."""
        length = len(episode.get('observations', []))
        if length <= self.num_unroll_steps:
            return 0
        return random.randint(0, length - self.num_unroll_steps - 1)
    
    def __len__(self) -> int:
        return self.size
    
    def get_stats(self) -> Dict:
        """Get buffer statistics."""
        return {
            'size': self.size,
            'capacity': self.capacity,
            'fill_ratio': self.size / self.capacity
        }


class EpisodeCollector:
    """Optimized episode collector with GPU tensor preloading."""
    
    def __init__(self, env, network, mcts, device='cuda'):
        self.env = env
        self.network = network
        self.mcts = mcts
        self.device = device
        
        self._obs_buffer = None
    
    @torch.no_grad()
    def collect_episode(self, temperature: float = 1.0) -> Dict:
        """Collect a single episode through self-play with GPU acceleration."""
        observations = []
        actions = []
        rewards = []
        policies = []
        values = []
        
        obs = self.env.reset()
        done = False
        step = 0
        
        self.network.eval()
        
        while not done:
            agent_actions = []
            agent_policies = []
            
            for agent_id in range(self.env.num_agents):
                obs_tensor = self._preprocess_observation(obs, agent_id)
                obs_tensor = obs_tensor.unsqueeze(0).to(self.device, non_blocking=True)
                
                action_probs, root = self.mcts.run_search(
                    self.network, 
                    obs_tensor,
                    self.env.action_space_size
                )
                
                if temperature == 0:
                    action = int(np.argmax(action_probs))
                else:
                    action_probs_temp = action_probs ** (1 / temperature)
                    action_probs_temp /= action_probs_temp.sum()
                    action = int(np.random.choice(len(action_probs_temp), p=action_probs_temp))
                
                agent_actions.append(action)
                agent_policies.append(action_probs)
            
            observations.append(obs)
            actions.append(agent_actions)
            policies.append(agent_policies)
            
            obs, reward, done, info = self.env.step(agent_actions)
            rewards.append(reward)
            
            step += 1
            
            if step < 30:
                temperature = 1.0
            elif step < 60:
                temperature = 0.5
            else:
                temperature = 0.25
        
        returns = self._calculate_returns(rewards)
        
        return {
            'observations': observations,
            'actions': actions,
            'rewards': rewards,
            'policies': policies,
            'returns': returns,
            'length': step,
            'total_reward': sum(sum(r) for r in rewards),
            'remaining_targets': self.env.remaining_targets
        }
    
    def _preprocess_observation(self, obs: Dict, agent_id: int) -> torch.Tensor:
        """Convert observation to tensor efficiently."""
        grid = obs['grid']
        height, width = grid.shape
        
        channels = np.zeros((5, height, width), dtype=np.float32)
        channels[0] = (grid == 1).astype(np.float32)
        
        for tx, ty in obs['targets']:
            if 0 <= tx < width and 0 <= ty < height:
                channels[1, ty, tx] = 1.0
        
        for i, (pos, role) in enumerate(zip(obs['agent_positions'], obs['agent_roles'])):
            x, y = pos
            if 0 <= x < width and 0 <= y < height:
                if role == 'good':
                    channels[2, y, x] = 1.0
                else:
                    channels[3, y, x] = 1.0
                if i == agent_id:
                    channels[4, y, x] = 1.0
        
        return torch.from_numpy(channels)
    
    def _calculate_returns(self, rewards: List[List[float]]) -> List[List[float]]:
        """Calculate discounted returns for each agent."""
        num_agents = len(rewards[0]) if rewards else 0
        returns = [[0.0 for _ in range(num_agents)] for _ in range(len(rewards))]
        
        discount = 0.997
        for agent_id in range(num_agents):
            G = 0.0
            for t in reversed(range(len(rewards))):
                G = rewards[t][agent_id] + discount * G
                returns[t][agent_id] = G
        
        return returns