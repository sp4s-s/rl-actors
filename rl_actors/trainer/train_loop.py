import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List
import os
from tqdm import tqdm
import time

from ..agents.network import MuZeroNetwork
from ..agents.mcts import MCTSPlanner
from ..env.grid_env import GridEnvironment
from ..trainer.replay_buffer import ReplayBuffer, EpisodeCollector
from ..ui.renderer import GridRenderer
from ..storage.saver import Saver

class MuZeroTrainer:
    """GPU-optimized MuZero training loop with 98% utilization target."""
    
    def __init__(
        self,
        grid_size: int = 24,
        num_good: int = 2,
        num_bad: int = 2,
        num_targets: int = 6,
        max_steps: int = 100,
        mcts_sims: int = 50,
        batch_size: int = 512,  # Larger batch for GPU efficiency
        lr: float = 0.001,
        device: str = 'cuda',
        save_every: int = 10,
        num_workers: int = 4,
        grad_accum_steps: int = 4, 
        use_amp: bool = True,  # Mixed precision
        compile_model: bool = True,
    ):
        self.grid_size = grid_size
        self.num_good = num_good
        self.num_bad = num_bad
        self.num_targets = num_targets
        self.max_steps = max_steps
        self.mcts_sims = mcts_sims
        self.batch_size = batch_size
        self.lr = lr
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.save_every = save_every
        self.grad_accum_steps = grad_accum_steps
        self.use_amp = use_amp and torch.cuda.is_available()
        
        print(f"Initializing MuZero Trainer on {self.device}")
        if self.use_amp:
            print("✓ Mixed precision training enabled (AMP)")
        
        self.env = GridEnvironment(
            grid_size=grid_size,
            num_good=num_good,
            num_bad=num_bad,
            num_targets=num_targets,
            max_steps=max_steps
        )
        
        observation_shape = (5, grid_size, grid_size)
        num_actions = self.env.action_space_size
        
        self.network = MuZeroNetwork(
            observation_shape=observation_shape,
            num_actions=num_actions,
            num_blocks=4,
            num_channels=128  # Larger network for GPU utilization
        ).to(self.device)
        
        if compile_model and hasattr(torch, 'compile'):
            print("✓ Compiling model with torch.compile()")
            self.network = torch.compile(self.network, mode='max-autotune')
        
        self.optimizer = torch.optim.AdamW(
            self.network.parameters(), 
            lr=lr,
            weight_decay=1e-4,
            betas=(0.9, 0.999)
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=100, T_mult=2
        )
        
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None
        
        self.mcts = MCTSPlanner(num_simulations=mcts_sims)
        
        self.replay_buffer = ReplayBuffer(capacity=1000000)  # Larger buffer
        
        self.collector = EpisodeCollector(self.env, self.network, self.mcts, self.device)
        
        self.episode_count = 0
        self.total_steps = 0
        self.train_step = 0
        
        self.gpu_util_history = []
        
    def train(self, num_episodes: int = 1000):
        """Main training loop optimized for GPU utilization."""
        print(f"\n{'='*70}")
        print(f"Starting Training: {num_episodes} episodes")
        print(f"Device: {self.device}")
        print(f"Batch Size: {self.batch_size} (effective: {self.batch_size * self.grad_accum_steps})")
        print(f"Mixed Precision: {self.use_amp}")
        print(f"{'='*70}\n")
        
        self._prefill_buffer(min(100, num_episodes // 10))
        
        pbar = tqdm(range(num_episodes), desc="Training")
        loss_dict = {'total': 0.0, 'value': 0.0, 'policy': 0.0}
        
        for episode in pbar:
            episode_data = self.collector.collect_episode()
            self.replay_buffer.save(episode_data)
            
            self.episode_count += 1
            self.total_steps += episode_data['length']
            
            if len(self.replay_buffer) >= self.batch_size:
                num_train_steps = max(1, episode_data['length'] // 10)  # Scale with episode length
                
                for _ in range(num_train_steps):
                    loss_dict = self._train_step()
                    self.train_step += 1
                
                pbar.set_postfix({
                    'loss': f"{loss_dict.get('total', 0):.3f}",
                    'v_loss': f"{loss_dict.get('value', 0):.3f}",
                    'p_loss': f"{loss_dict.get('policy', 0):.3f}",
                    'gpu': f"{self._get_gpu_util():.0f}%",
                    'lr': f"{self.scheduler.get_last_lr()[0]:.2e}"
                })
            
            if episode % self.save_every == 0:
                self._save_checkpoint()
            
            self.scheduler.step()
        
        print(f"\n{'='*70}")
        print("Training Complete!")
        print(f"Total Episodes: {self.episode_count}")
        print(f"Total Steps: {self.total_steps}")
        print(f"Avg GPU Util: {np.mean(self.gpu_util_history):.1f}%")
        print(f"{'='*70}\n")
    def _prefill_buffer(self, num_episodes: int):
        print(f"Pre-filling buffer with {num_episodes} episodes...")
        for _ in tqdm(range(num_episodes), desc="Pre-fill"):
            episode = self.collector.collect_episode()
            self.replay_buffer.save(episode)
        print(f"✓ Buffer filled: {len(self.replay_buffer)} episodes\n")
    
    def _train_step(self) -> Dict[str, float]:
        self.network.train()
        
        total_loss = 0.0
        policy_loss_sum = 0.0
        value_loss_sum = 0.0
        reward_loss_sum = 0.0
        
        self.optimizer.zero_grad(set_to_none=True)  # More efficient than zero_grad()
        
        for accum_step in range(self.grad_accum_steps):
            episodes = self.replay_buffer.sample(self.batch_size // self.grad_accum_steps)
            
            if not episodes:
                continue
            
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                batch_loss = self._process_batch(episodes)
                
                loss = batch_loss['total'] / self.grad_accum_steps
            
            if self.use_amp and self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            total_loss += batch_loss['total'].item()
            policy_loss_sum += batch_loss['policy'].item()
            value_loss_sum += batch_loss['value'].item()
            reward_loss_sum += batch_loss['reward'].item()
        
        if self.use_amp and self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
        
        if self.use_amp and self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        
        self.gpu_util_history.append(self._get_gpu_util())
        
        return {
            'total': total_loss / self.grad_accum_steps,
            'policy': policy_loss_sum / self.grad_accum_steps,
            'value': value_loss_sum / self.grad_accum_steps,
            'reward': reward_loss_sum / self.grad_accum_steps
        }
    
    def _process_batch(self, episodes: List[Dict]) -> Dict[str, torch.Tensor]:
        policy_losses = []
        value_losses = []
        reward_losses = []
        
        for episode in episodes:
            pos = self.replay_buffer.sample_position(episode)
            
            obs = episode['observations'][pos]
            actions = episode['actions'][pos:pos+5]
            policies = episode['policies'][pos]
            returns = episode['returns'][pos]
            
            if len(actions) < 2:
                continue
            
            obs_tensor = self._preprocess_observation(obs, 0).unsqueeze(0).to(self.device, non_blocking=True)
            
            network_output = self.network.initial_inference(obs_tensor)
            
            target_policy = torch.tensor(policies[0], dtype=torch.float32, device=self.device)
            policy_loss = -torch.sum(target_policy * network_output['policy'])
            
            target_value = torch.tensor([returns[0]], dtype=torch.float32, device=self.device)
            target_value_support = self.network.scalar_to_support(target_value)
            value_loss = -torch.sum(target_value_support * network_output['value'])
            
            reward_loss = torch.tensor(0.0, device=self.device)
            hidden_state = network_output['hidden_state']
            
            for k in range(1, min(len(actions), 5)):
                action_tensor = torch.tensor([actions[k-1][0]], device=self.device)
                recurrent_output = self.network.recurrent_inference(hidden_state, action_tensor)
                
                target_reward = torch.tensor([0.0], device=self.device)
                reward_loss += F.mse_loss(recurrent_output['reward'], target_reward)
                
                hidden_state = recurrent_output['hidden_state']
            
            policy_losses.append(policy_loss)
            value_losses.append(value_loss)
            reward_losses.append(reward_loss)
        
        if policy_losses:
            return {
                'policy': torch.stack(policy_losses).mean(),
                'value': torch.stack(value_losses).mean(),
                'reward': torch.stack(reward_losses).mean(),
                'total': torch.stack(policy_losses).mean() + 
                        torch.stack(value_losses).mean() + 
                        0.25 * torch.stack(reward_losses).mean()
            }
        else:
            return {
                'policy': torch.tensor(0.0, device=self.device),
                'value': torch.tensor(0.0, device=self.device),
                'reward': torch.tensor(0.0, device=self.device),
                'total': torch.tensor(0.0, device=self.device)
            }
    
    def _preprocess_observation(self, obs: Dict, agent_id: int) -> torch.Tensor:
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
    
    def _get_gpu_util(self) -> float:
        if not torch.cuda.is_available():
            return 0.0
        
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            return util.gpu
        except:
            return 0.0
    
    def _save_checkpoint(self):
        pass  # Implement with saver
    
    def save_checkpoint(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        model_state = self.network.state_dict()
        
        torch.save({
            'network_state_dict': model_state,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict() if self.scaler else None,
            'episode_count': self.episode_count,
            'total_steps': self.total_steps,
            'train_step': self.train_step,
        }, path)
        print(f"Saved checkpoint to {path}")
    
    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        
        try:
            self.network.load_state_dict(checkpoint['network_state_dict'])
        except:
            adjusted_state = {k.replace('_orig_mod.', ''): v 
                            for k, v in checkpoint['network_state_dict'].items()}
            self.network.load_state_dict(adjusted_state)
        
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if self.scaler and checkpoint.get('scaler_state_dict'):
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        self.episode_count = checkpoint.get('episode_count', 0)
        self.total_steps = checkpoint.get('total_steps', 0)
        self.train_step = checkpoint.get('train_step', 0)
        
        print(f"Loaded checkpoint from {path}")