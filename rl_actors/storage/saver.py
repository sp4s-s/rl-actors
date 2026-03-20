import os
import json
from datetime import datetime
from typing import Dict, Optional
import torch

class Saver:
    """Handles saving and loading of checkpoints, episodes, and configurations."""
    
    def __init__(self, base_dir: str = "runs"):
        self.base_dir = base_dir
        self.current_run_dir = None
        self.checkpoints_dir = None
        self.episodes_dir = None
        self.animations_dir = None
        self.logs_dir = None
    
    def create_run_directory(self, run_type: str = "train") -> str:
        """Create timestamped directory for a new run."""
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.current_run_dir = os.path.join(self.base_dir, run_type, timestamp)
        
        self.checkpoints_dir = os.path.join(self.current_run_dir, "checkpoints")
        self.episodes_dir = os.path.join(self.current_run_dir, "episodes")
        self.animations_dir = os.path.join(self.current_run_dir, "animations")
        self.logs_dir = os.path.join(self.current_run_dir, "logs")
        
        for dir_path in [self.checkpoints_dir, self.episodes_dir, 
                        self.animations_dir, self.logs_dir]:
            os.makedirs(dir_path, exist_ok=True)
        
        print(f"Created run directory: {self.current_run_dir}")
        return self.current_run_dir
    
    def save_checkpoint(self, network_state: Dict, optimizer_state: Dict, 
                       episode: int, path: Optional[str] = None) -> str:
        """Save model checkpoint."""
        if path is None:
            path = os.path.join(self.checkpoints_dir, f"checkpoint_{episode:06d}.pt")
        
        checkpoint = {
            'network_state_dict': network_state,
            'optimizer_state_dict': optimizer_state,
            'episode': episode,
            'timestamp': datetime.now().isoformat()
        }
        
        torch.save(checkpoint, path)
        return path
    
    def save_latest_checkpoint(self, network_state: Dict, optimizer_state: Dict, 
                              episode: int) -> str:
        """Save latest checkpoint (overwrites previous)."""
        path = os.path.join(self.checkpoints_dir, "latest.pt")
        return self.save_checkpoint(network_state, optimizer_state, episode, path)
    
    def save_best_checkpoint(self, network_state: Dict, optimizer_state: Dict, 
                            episode: int, metric: float) -> str:
        """Save best checkpoint based on metric."""
        path = os.path.join(self.checkpoints_dir, "best.pt")
        checkpoint = {
            'network_state_dict': network_state,
            'optimizer_state_dict': optimizer_state,
            'episode': episode,
            'metric': metric,
            'timestamp': datetime.now().isoformat()
        }
        torch.save(checkpoint, path)
        return path
    
    def save_episode(self, episode_data: Dict, episode_num: int) -> str:
        """Save episode data as JSON."""
        path = os.path.join(self.episodes_dir, f"episode_{episode_num:06d}.json")
        
        serializable_data = self._make_serializable(episode_data)
        
        with open(path, 'w') as f:
            json.dump(serializable_data, f, indent=2)
        
        return path
    
    def save_config(self, config: Dict) -> str:
        """Save configuration as JSON."""
        path = os.path.join(self.current_run_dir, "config.json")
        
        with open(path, 'w') as f:
            json.dump(config, f, indent=2)
        
        return path
    
    def save_metrics(self, metrics: Dict, filename: str = "metrics.json") -> str:
        """Save metrics as JSON."""
        path = os.path.join(self.current_run_dir, filename)
        
        with open(path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        return path
    
    def load_checkpoint(self, path: str) -> Dict:
        """Load checkpoint from path."""
        return torch.load(path, map_location='cpu')
    
    def _make_serializable(self, obj):
        """Convert objects to JSON-serializable format."""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, (int, float, str, bool)):
            return obj
        elif isinstance(obj, torch.Tensor):
            return obj.cpu().numpy().tolist()
        elif isinstance(obj, type(None)):
            return None
        else:
            return str(obj)
    
    def get_run_directory(self) -> Optional[str]:
        """Get current run directory."""
        return self.current_run_dir