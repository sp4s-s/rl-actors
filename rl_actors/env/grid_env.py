from typing import Dict, List, Tuple, Optional
import numpy as np
import random
from dataclasses import dataclass
from collections import deque

@dataclass
class AgentState:
    """State of an agent in the environment."""
    position: Tuple[int, int]
    role: str 
    reached_target: bool = False

class GridEnvironment:
    """Multi-agent grid environment with hidden roles."""
    
    EMPTY = 0
    WALL = 1
    TARGET = 2
    GOOD_AGENT = 3
    BAD_AGENT = 4
    
    ROLE_GOOD = 'good'
    ROLE_BAD = 'bad'
    
    ACTION_UP = 0
    ACTION_DOWN = 1
    ACTION_LEFT = 2
    ACTION_RIGHT = 3
    ACTION_STAY = 4
    
    def __init__(
        self,
        grid_size: int = 24,
        num_good: int = 2,
        num_bad: int = 2,
        num_targets: int = 6,
        max_steps: int = 100,
        wall_prob: float = 0.15,
        seed: Optional[int] = None
    ):
        self.grid_size = min(grid_size, 64)  # Max 64
        self.num_good = num_good
        self.num_bad = num_bad
        self.num_targets = num_targets
        self.max_steps = max_steps
        self.wall_prob = wall_prob
        
        self.rng = random.Random(seed)
        self.np_rng = np.random.RandomState(seed)
        
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        self.agents: List[AgentState] = []
        self.targets: List[Tuple[int, int]] = []
        self.step_count = 0
        self.episode_done = False
        self.remaining_targets = num_targets
        
        self.history = []
        
        self.reset()
    
    def reset(self, seed: Optional[int] = None) -> Dict:
        """Reset environment to initial state."""
        if seed is not None:
            self.rng = random.Random(seed)
            self.np_rng = np.random.RandomState(seed)
        
        self.grid.fill(self.EMPTY)
        self.agents = []
        self.targets = []
        self.step_count = 0
        self.episode_done = False
        self.remaining_targets = self.num_targets
        self.history = []
        
        self._generate_walls()
        
        self._place_targets()
        
        self._place_agents()
        
        self._record_state()
        
        return self.get_observation()
    
    def _generate_walls(self):
        """Generate random walls on the grid."""
        for y in range(self.grid_size):
            for x in range(self.grid_size):
                if self.rng.random() < self.wall_prob:
                    self.grid[y, x] = self.WALL
        
        self.grid[0, :] = self.WALL
        self.grid[-1, :] = self.WALL
        self.grid[:, 0] = self.WALL
        self.grid[:, -1] = self.WALL
    
    def _place_targets(self):
        """Place targets on empty cells."""
        empty_cells = self._get_empty_cells()
        self.rng.shuffle(empty_cells)
        
        for i in range(min(self.num_targets, len(empty_cells))):
            pos = empty_cells[i]
            self.targets.append(pos)
            self.grid[pos[1], pos[0]] = self.TARGET
    
    def _place_agents(self):
        """Place agents on empty cells with assigned roles."""
        empty_cells = self._get_empty_cells()
        self.rng.shuffle(empty_cells)
        
        for i in range(self.num_good):
            if i < len(empty_cells):
                pos = empty_cells[i]
                self.agents.append(AgentState(position=pos, role=self.ROLE_GOOD))
        
        for i in range(self.num_bad):
            idx = self.num_good + i
            if idx < len(empty_cells):
                pos = empty_cells[idx]
                self.agents.append(AgentState(position=pos, role=self.ROLE_BAD))
    
    def _get_empty_cells(self) -> List[Tuple[int, int]]:
        """Get list of empty cell positions."""
        empty = []
        for y in range(1, self.grid_size - 1):
            for x in range(1, self.grid_size - 1):
                if self.grid[y, x] == self.EMPTY:
                    empty.append((x, y))
        return empty
    
    def get_observation(self) -> Dict:
        """Get observation for all agents."""
        obs = {
            'grid': self.grid.copy(),
            'agent_positions': [agent.position for agent in self.agents],
            'agent_roles': [agent.role for agent in self.agents],
            'targets': self.targets.copy(),
            'remaining_targets': self.remaining_targets,
            'step_count': self.step_count,
            'max_steps': self.max_steps
        }
        return obs
    
    def get_state(self) -> Dict:
        """Get full environment state."""
        return {
            'grid': self.grid.copy(),
            'positions': [agent.position for agent in self.agents],
            'roles': [agent.role for agent in self.agents],
            'targets': self.targets.copy(),
            'remaining_targets': self.remaining_targets,
            'step_count': self.step_count,
            'episode_done': self.episode_done
        }
    
    def step(self, actions: List[int]) -> Tuple[Dict, List[float], bool, Dict]:
        """
        Execute one step with actions from all agents.
        
        Returns:
            observation, rewards, done, info
        """
        if self.episode_done:
            return self.get_observation(), [0.0] * len(self.agents), True, {}
        
        rewards = [0.0] * len(self.agents)
        
        new_positions = []
        for i, (agent, action) in enumerate(zip(self.agents, actions)):
            new_pos = self._get_new_position(agent.position, action)
            new_positions.append((i, new_pos))
        
        occupied = set()
        for i, (agent_idx, new_pos) in enumerate(new_positions):
            agent = self.agents[agent_idx]
            
            if self._is_wall(new_pos):
                new_pos = agent.position  # Stay in place
            
                new_pos = agent.position  # Stay in place
            
            occupied.add(new_pos)
            agent.position = new_pos
        
        for i, agent in enumerate(self.agents):
            if agent.role == self.ROLE_GOOD and not agent.reached_target:
                if agent.position in self.targets:
                    agent.reached_target = True
                    rewards[i] = 1.0
                    self.remaining_targets -= 1
                    self.targets.remove(agent.position)
                    self.grid[agent.position[1], agent.position[0]] = self.EMPTY
        
        for i, agent in enumerate(self.agents):
            if agent.role == self.ROLE_BAD:
                for j, other_agent in enumerate(self.agents):
                    if other_agent.role == self.ROLE_GOOD and not other_agent.reached_target:
                        dist = self._manhattan_distance(agent.position, other_agent.position)
                        if dist <= 2:
                            # Bonus for being close to good agents
                            rewards[i] += 0.1  
        
        self.step_count += 1
        
        self.episode_done = (
            self.remaining_targets == 0 or
            self.step_count >= self.max_steps
        )
        
        self._record_state()
        
        info = {
            'remaining_targets': self.remaining_targets,
            'step_count': self.step_count
        }
        
        return self.get_observation(), rewards, self.episode_done, info
    
    def _get_new_position(self, pos: Tuple[int, int], action: int) -> Tuple[int, int]:
        """Calculate new position given action."""
        x, y = pos
        if action == self.ACTION_UP:
            return (x, y - 1)
        elif action == self.ACTION_DOWN:
            return (x, y + 1)
        elif action == self.ACTION_LEFT:
            return (x - 1, y)
        elif action == self.ACTION_RIGHT:
            return (x + 1, y)
        else:  # ACTION_STAY
            return pos
    
    def _is_wall(self, pos: Tuple[int, int]) -> bool:
        """Check if position is a wall or out of bounds."""
        x, y = pos
        if x < 0 or x >= self.grid_size or y < 0 or y >= self.grid_size:
            return True
        return self.grid[y, x] == self.WALL
    
    def _manhattan_distance(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
        """Calculate Manhattan distance between two positions."""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    def _record_state(self):
        """Record current state for animation."""
        state = {
            'grid': self.grid.copy(),
            'agents': [(agent.position, agent.role) for agent in self.agents],
            'targets': self.targets.copy(),
            'remaining_targets': self.remaining_targets,
            'step_count': self.step_count
        }
        self.history.append(state)
    
    def get_history(self) -> List[Dict]:
        """Get episode history for rendering."""
        return self.history
    
    @property
    def num_agents(self) -> int:
        return len(self.agents)
    
    @property
    def action_space_size(self) -> int:
        return 5  
        # Up, Down, Left, Right, Stay