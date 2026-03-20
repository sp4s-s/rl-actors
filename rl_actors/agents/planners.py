"""
Planner registry and interface for RL Actors.
Allows registration of custom planners with validation.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional, Callable, Type
import numpy as np

class BasePlanner(ABC):
    """Abstract base class for all planners."""
    
    @abstractmethod
    def search(self, env, agent_id: int, action_space_size: int) -> np.ndarray:
        """
        Plan the next action given the environment state.
        
        Args:
            env: The GridEnvironment instance
            agent_id: ID of the agent being controlled
            action_space_size: Number of possible actions
            
        Returns:
            action_probs: Probability distribution over actions (numpy array)
        """
        pass
    
    def reset(self):
        """Reset planner state (optional, called at episode start)."""
        pass


class PlannerRegistry:
    """Registry for planners with validation."""
    
    def __init__(self):
        self._planners: Dict[str, Type[BasePlanner]] = {}
    
    def register(self, name: str, planner_class: Type[BasePlanner], override: bool = False):
        """
        Register a planner class.
        
        Args:
            name: Unique identifier for the planner
            planner_class: Class that inherits from BasePlanner
            override: Whether to override existing planner
            
        Raises:
            ValueError: If name already exists and override=False
            TypeError: If planner_class doesn't inherit from BasePlanner
        """
        if not issubclass(planner_class, BasePlanner):
            raise TypeError(
                f"Planner class {planner_class.__name__} must inherit from BasePlanner. "
                f"See examples/custom_planner_example.py for reference."
            )
        
        if name in self._planners and not override:
            raise ValueError(
                f"Planner '{name}' already registered. "
                f"Use override=True to replace, or choose a different name."
            )
        
        self._planners[name] = planner_class
    
    def get(self, name: str, **kwargs) -> BasePlanner:
        """
        Get a planner instance by name.
        
        Args:
            name: Name of the registered planner
            **kwargs: Arguments to pass to planner constructor
            
        Returns:
            Instance of the planner
            
        Raises:
            ValueError: If planner name is not registered
        """
        if name not in self._planners:
            available = list(self._planners.keys())
            raise ValueError(
                f"Unknown planner: '{name}'. "
                f"Available planners: {available}\n"
                f"To register a custom planner, use:\n"
                f"  from rl_actors.agents.planners import register_planner, BasePlanner\n"
                f"  register_planner('my_planner', MyPlannerClass)"
            )
        
        planner_class = self._planners[name]
        return planner_class(**kwargs)
    
    def list_planners(self) -> List[str]:
        """Get list of all registered planner names."""
        return list(self._planners.keys())
    
    def unregister(self, name: str):
        """Remove a planner from the registry."""
        if name in self._planners:
            del self._planners[name]


# Global registry instance
_registry = PlannerRegistry()

def register_planner(name: str, planner_class: Type[BasePlanner], override: bool = False):
    """Register a planner in the global registry."""
    _registry.register(name, planner_class, override)

def get_planner(name: str, **kwargs) -> BasePlanner:
    """Get a planner from the global registry."""
    return _registry.get(name, **kwargs)

def list_planners() -> List[str]:
    """List all registered planners."""
    return _registry.list_planners()



class RandomPlanner(BasePlanner):
    """Random action selection planner."""
    
    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.RandomState(seed)
    
    def search(self, env, agent_id: int, action_space_size: int) -> np.ndarray:
        """Return uniform random action probabilities."""
        probs = np.ones(action_space_size) / action_space_size
        return probs


class GreedyPlanner(BasePlanner):
    """Greedy planner that moves toward nearest target."""
    
    def __init__(self, noise: float = 0.1):
        self.noise = noise
    
    def search(self, env, agent_id: int, action_space_size: int) -> np.ndarray:
        """Move greedily toward nearest target."""
        state = env.get_state()
        pos = state['positions'][agent_id]
        targets = state['targets']
        
        if not targets:
            return np.ones(action_space_size) / action_space_size
        
        min_dist = float('inf')
        best_target = targets[0]
        
        for target in targets:
            dist = abs(pos[0] - target[0]) + abs(pos[1] - target[1])
            if dist < min_dist:
                min_dist = dist
                best_target = target
        
        dx = best_target[0] - pos[0]
        dy = best_target[1] - pos[1]
        
        action_probs = np.ones(action_space_size) * self.noise
        
        if abs(dx) > abs(dy):
            if dx > 0:
                action_probs[3] = 1.0  # Right
            else:
                action_probs[2] = 1.0  # Left
        else:
            if dy > 0:
                action_probs[1] = 1.0  # Down
            else:
                action_probs[0] = 1.0
        
        return action_probs / action_probs.sum()


class HeuristicPlanner(BasePlanner):
    """Heuristic planner with obstacle avoidance."""
    
    def __init__(self, target_weight: float = 1.0, obstacle_penalty: float = 0.5):
        self.target_weight = target_weight
        self.obstacle_penalty = obstacle_penalty
    
    def search(self, env, agent_id: int, action_space_size: int) -> np.ndarray:
        """Score actions based on heuristics."""
        state = env.get_state()
        pos = state['positions'][agent_id]
        grid = state['grid']
        targets = state['targets']
        
        action_scores = np.zeros(action_space_size)
        
        for action in range(min(action_space_size, 4)):
            next_pos = self._get_next_pos(pos, action)
            
            x, y = next_pos
            if x < 0 or x >= env.grid_size or y < 0 or y >= env.grid_size:
                action_scores[action] = -1.0
                continue
            if grid[y, x] == 1:
                action_scores[action] = -1.0
                continue
            if targets:
                min_dist = min(abs(next_pos[0] - t[0]) + abs(next_pos[1] - t[1]) 
                              for t in targets)
                action_scores[action] = -min_dist * self.target_weight
            else:
                action_scores[action] = 0.0
        
        exp_scores = np.exp(action_scores - np.max(action_scores))
        probs = exp_scores / exp_scores.sum()
        
        return probs
    
    def _get_next_pos(self, pos, action):
        """Calculate next position."""
        x, y = pos
        if action == 0:  # Up
            return (x, y - 1)
        elif action == 1:  # Down
            return (x, y + 1)
        elif action == 2:  # Left
            return (x - 1, y)
        elif action == 3:  # Right
            return (x + 1, y)
        return pos


class AStarPlanner(BasePlanner):
    """A* pathfinding planner."""
    
    def __init__(self, max_depth: int = 50):
        self.max_depth = max_depth
    
    def search(self, env, agent_id: int, action_space_size: int) -> np.ndarray:
        """Use A* to find path to nearest target."""
        import heapq
        
        state = env.get_state()
        start = state['positions'][agent_id]
        targets = state['targets']
        grid = state['grid']
        
        if not targets:
            return np.ones(action_space_size) / action_space_size
        
        def heuristic(pos):
            return min(abs(pos[0] - t[0]) + abs(pos[1] - t[1]) for t in targets)
        
        open_set = [(heuristic(start), 0, start, [])]
        visited = {start}
        
        while open_set:
            _, cost, current, path = heapq.heappop(open_set)
            
            if current in targets:
                if path:
                    action_probs = np.ones(action_space_size) * 0.05
                    action_probs[path[0]] = 0.8
                    return action_probs / action_probs.sum()
                break
            
            if cost >= self.max_depth:
                continue
            
            for action in range(4):
                next_pos = self._get_next_pos(current, action)
                
                if next_pos in visited:
                    continue
                
                x, y = next_pos
                if x < 0 or x >= env.grid_size or y < 0 or y >= env.grid_size:
                    continue
                if grid[y, x] == 1:  # Wall
                    continue
                
                visited.add(next_pos)
                priority = cost + 1 + heuristic(next_pos)
                heapq.heappush(open_set, (priority, cost + 1, next_pos, path + [action]))
        
        return np.ones(action_space_size) / action_space_size
    
    def _get_next_pos(self, pos, action):
        """Calculate next position."""
        x, y = pos
        if action == 0:
            return (x, y - 1)
        elif action == 1:
            return (x, y + 1)
        elif action == 2:
            return (x - 1, y)
        elif action == 3:
            return (x + 1, y)



def _register_builtin_planners():
    """Register all built-in planners."""
    register_planner('random', RandomPlanner)
    register_planner('greedy', GreedyPlanner)
    register_planner('heuristic', HeuristicPlanner)
    register_planner('astar', AStarPlanner)

_register_builtin_planners()