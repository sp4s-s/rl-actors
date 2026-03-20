import torch
import numpy as np
from typing import Dict, List, Optional
from tqdm import tqdm
import os

from ..agents.network import MuZeroNetwork
from ..agents.planners import get_planner, list_planners, BasePlanner
from ..agents.mcts import MCTSPlanner
from ..env.grid_env import GridEnvironment
from ..ui.renderer import GridRenderer
from ..storage.saver import Saver

class InferenceEngine:
    """Run inference with trained models."""
    
    def __init__(
        self,
        checkpoint_path: str,
        grid_size: int = 24,
        num_good: int = 2,
        num_bad: int = 2,
        num_targets: int = 6,
        max_steps: int = 100,
        planner: str = 'mcts',
        mcts_sims: int = 50,
        device: str = 'cpu',
        resolution: int = 720,
        fps: int = 30
    ):
        self.checkpoint_path = checkpoint_path
        self.grid_size = grid_size
        self.num_good = num_good
        self.num_bad = num_bad
        self.num_targets = num_targets
        self.max_steps = max_steps
        self.planner_name = planner
        self.device = device
        self.resolution = resolution
        self.fps = fps
        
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
            num_channels=64
        ).to(device)
        
        self._load_checkpoint()
        self.network.eval()
        
        if planner == 'mcts':
            self.planner = MCTSPlanner(num_simulations=mcts_sims)
            self.planner.set_network(self.network)
        else:
            try:
                self.planner = get_planner(planner)
            except ValueError as e:
                available = list_planners()
                raise ValueError(f"{e}\nAvailable planners: {available}")
        
        self.renderer = GridRenderer(
            grid_size=grid_size,
            resolution=resolution,
            fps=fps
        )
        
        self.saver = Saver()
    
    def _load_checkpoint(self):
        """Load model checkpoint."""
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        print(f"Loaded checkpoint from {self.checkpoint_path}")
    
    def run_episodes(self, num_episodes: int = 10, save_animations: bool = True) -> Dict:
        """Run multiple inference episodes."""
        self.saver.create_run_directory("inference")
        
        config = {
            'checkpoint': self.checkpoint_path,
            'grid_size': self.grid_size,
            'num_good': self.num_good,
            'num_bad': self.num_bad,
            'num_targets': self.num_targets,
            'max_steps': self.max_steps,
            'planner': self.planner_name,
            'num_episodes': num_episodes
        }
        self.saver.save_config(config)
        
        results = []
        
        for episode in tqdm(range(num_episodes), desc="Inference"):
            result = self._run_single_episode(episode, save_animations)
            results.append(result)
        
        metrics = self._calculate_metrics(results)
        self.saver.save_metrics(metrics)
        
        return metrics
    
    def _run_single_episode(self, episode_num: int, save_animation: bool = True) -> Dict:
        """Run a single inference episode."""
        obs = self.env.reset()
        done = False
        step = 0
        total_rewards = [0.0] * self.env.num_agents
        
        while not done:
            agent_actions = []
            
            for agent_id in range(self.env.num_agents):
                if self.planner_name == 'mcts':
                    action_probs = self.planner.search(
                        self.env,
                        agent_id,
                        self.env.action_space_size
                    )
                    action = np.argmax(action_probs)
                else:
                    action_probs = self.planner.search(
                        self.env,
                        agent_id,
                        self.env.action_space_size
                    )
                    action = np.argmax(action_probs)
                
                agent_actions.append(action)
            
            obs, rewards, done, info = self.env.step(agent_actions)
            
            for i, r in enumerate(rewards):
                total_rewards[i] += r
            
            step += 1
        
        history = self.env.get_history()
        
        if save_animation and self.saver.animations_dir:
            anim_path = os.path.join(
                self.saver.animations_dir,
                f"infer-ep-{episode_num:06d}.mp4"
            )
            title = f"Episode {episode_num} - {self.planner_name.upper()}"
            self.renderer.render_episode(history, anim_path, title)
        
        return {
            'episode': episode_num,
            'steps': step,
            'total_rewards': total_rewards,
            'remaining_targets': self.env.remaining_targets,
            'success': self.env.remaining_targets == 0
        }
    
    def _preprocess_observation(self, obs: Dict, agent_id: int) -> torch.Tensor:
        """Convert observation to tensor."""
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
    
    def _calculate_metrics(self, results: List[Dict]) -> Dict:
        """Calculate aggregate metrics."""
        total_episodes = len(results)
        success_count = sum(1 for r in results if r['success'])
        avg_steps = np.mean([r['steps'] for r in results])
        avg_rewards = np.mean([np.mean(r['total_rewards']) for r in results])
        
        good_rewards = []
        bad_rewards = []
        
        for r in results:
            good_rewards.extend(r['total_rewards'][:self.num_good])
            bad_rewards.extend(r['total_rewards'][self.num_good:self.num_good + self.num_bad])
        
        return {
            'total_episodes': total_episodes,
            'success_rate': success_count / total_episodes,
            'avg_steps': avg_steps,
            'avg_total_reward': avg_rewards,
            'avg_good_reward': np.mean(good_rewards) if good_rewards else 0,
            'avg_bad_reward': np.mean(bad_rewards) if bad_rewards else 0,
            'planner': self.planner_name
        }