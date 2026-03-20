import torch
import torch.nn.functional as F
import math
import numpy as np
from typing import Dict, List, Tuple
from .planners import BasePlanner, register_planner

class Node:
    """Node in the MCTS search tree."""
    
    def __init__(self, prior: float):
        self.visit_count = 0
        self.prior = prior
        self.value_sum = 0.0
        self.children = {}
        self.hidden_state = None
        self.reward = 0.0
    
    def expanded(self) -> bool:
        return len(self.children) > 0
    
    def value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

class MCTSPlanner(BasePlanner):
    """Monte Carlo Tree Search for MuZero."""
    
    def __init__(self, num_simulations: int = 50, c_puct: float = 1.25, c_visit: float = 50.0):
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.c_visit = c_visit
        self._network = None
    
    def search(self, env, agent_id: int, action_space_size: int) -> np.ndarray:
        """Run MCTS from current environment state."""
        if self._network is None:
            return np.ones(action_space_size) / action_space_size
        
        obs = env.get_observation()
        obs_tensor = self._preprocess_obs(obs, agent_id)
        obs_tensor = obs_tensor.unsqueeze(0).to(next(self._network.parameters()).device)
        
        with torch.no_grad():
            action_probs, _ = self.run_search(self._network, obs_tensor, action_space_size)
        
        return action_probs
    
    def run_search(self, network, root_observation, action_space_size):
        """Run MCTS from root observation."""
        with torch.no_grad():
            network_output = network.initial_inference(root_observation)
        
        root = Node(0)
        root.hidden_state = network_output['hidden_state']
        
        policy = torch.exp(network_output['policy']).cpu().numpy()[0]
        policy = self._add_exploration_noise(policy)
        
        for action in range(action_space_size):
            root.children[action] = Node(policy[action])
        
        for _ in range(self.num_simulations):
            node = root
            search_path = [node]
            action_history = []
            
            while node.expanded():
                action, node = self._select_child(node)
                search_path.append(node)
                action_history.append(action)
            
            parent = search_path[-2]
            action = action_history[-1]
            
            with torch.no_grad():
                network_output = network.recurrent_inference(parent.hidden_state, 
                                                             torch.tensor([action], device=parent.hidden_state.device))
            
            node.hidden_state = network_output['hidden_state']
            node.reward = network_output['reward'].item()
            
            policy = torch.exp(network_output['policy']).cpu().numpy()[0]
            value = network.value_to_scalar(network_output['value']).item()
            
            for a in range(action_space_size):
                node.children[a] = Node(policy[a])
            
            self._backpropagate(search_path, value, network)
        
        visit_counts = [(action, child.visit_count) for action, child in root.children.items()]
        _, counts = zip(*visit_counts)
        total_visits = sum(counts)
        
        action_probs = np.zeros(action_space_size, dtype=np.float32)
        for action, count in visit_counts:
            action_probs[action] = count / total_visits
        
        return action_probs, root
    
    def _select_child(self, node: Node) -> Tuple[int, Node]:
        """Select child with highest UCB score."""
        best_score = -float('inf')
        best_action: int = 0
        best_child: Node = list(node.children.values())[0]
        
        for action, child in node.children.items():
            score = self._ucb_score(node, child)
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child
        
        return best_action, best_child
    
    def _ucb_score(self, parent: Node, child: Node) -> float:
        """Calculate UCB score for child selection."""
        pb_c = math.log((parent.visit_count + self.c_visit + 1) / self.c_visit) + self.c_puct
        pb_c *= math.sqrt(parent.visit_count) / (child.visit_count + 1)
        
        prior_score = pb_c * child.prior
        value_score = child.value()
        
        return prior_score + value_score
    
    def _backpropagate(self, search_path: List[Node], value: float, network):
        """Backpropagate value up the search path."""
        for node in reversed(search_path):
            node.value_sum += value
            node.visit_count += 1
            value = node.reward + 0.997 * value  # Discount factor
    
    def _add_exploration_noise(self, policy: np.ndarray) -> np.ndarray:
        """Add Dirichlet noise for exploration at root."""
        noise = np.random.dirichlet([0.25] * len(policy))
        return 0.75 * policy + 0.25 * noise
    
    def _preprocess_obs(self, obs, agent_id):
        """Preprocess observation for network."""
        
        import torch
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
    
    def set_network(self, network):
        """Set the neural network for MCTS."""
        self._network = network


class BFSPlanner(BasePlanner):
    """Breadth-First Search planner (baseline)."""
    
    def __init__(self, max_depth: int = 10):
        self.max_depth = max_depth
    
    def search(self, env, agent_id: int, action_space_size: int) -> np.ndarray:
        """Simple BFS for shortest path to target."""
        from collections import deque
        
        state = env.get_state()
        pos = state['positions'][agent_id]
        targets = state['targets']
        
        if not targets:
            return np.ones(action_space_size) / action_space_size
        
        visited = set()
        queue = deque([(pos, [])])
        visited.add(pos)
        
        best_path = []
        
        while queue and len(best_path) == 0:
            current_pos, path = queue.popleft()
            
            if current_pos in targets:
                best_path = path
                break
            
            if len(path) >= self.max_depth:
                continue
            
            for action in range(min(action_space_size, 4)):  # Up, Down, Left, Right
                next_pos = self._get_next_pos(current_pos, action)
                if next_pos not in visited and self._is_valid(env, next_pos):
                    visited.add(next_pos)
                    queue.append((next_pos, path + [action]))
        
        action_probs = np.ones(action_space_size) * 0.1
        if best_path:
            action_probs[best_path[0]] = 0.6
        
        return action_probs / action_probs.sum()
    
    def _get_next_pos(self, pos, action):
        """Get next position given action."""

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
    
    def _is_valid(self, env, pos):
        """Check if position is valid (not wall, in bounds)."""
        x, y = pos
        grid = env.grid
        height, width = grid.shape
        
        if x < 0 or x >= width or y < 0 or y >= height:
            return False
        if grid[y, x] == 1:  # Wall
            return False
        return True


class MinimaxPlanner(BasePlanner):
    """Minimax planner for competitive scenarios."""
    
    def __init__(self, depth: int = 3):
        self.depth = depth
    
    def search(self, env, agent_id: int, action_space_size: int) -> np.ndarray:
        """Minimax search assuming other agents are adversaries."""
        best_action = 0
        best_value = -float('inf')
        
        for action in range(min(action_space_size, 4)):
            value = self._minimax(env, agent_id, action, self.depth, True)
            if value > best_value:
                best_value = value
                best_action = action
        
        action_probs = np.ones(action_space_size) * 0.05
        action_probs[best_action] = 0.8
        return action_probs / action_probs.sum()
    
    def _minimax(self, env, agent_id, action, depth, is_maximizing):
        """Recursive minimax evaluation."""
        if depth == 0:
            return self._evaluate_state(env, agent_id)
        
        if is_maximizing:
            value = -float('inf')
            for a in range(4):
                value = max(value, self._evaluate_state(env, agent_id) * (depth / self.depth))
            return value
        else:
            value = float('inf')
            num_agents = env.num_agents
            for opp_id in range(num_agents):
                if opp_id != agent_id:
                    for a in range(4):
                        value = min(value, self._evaluate_state(env, agent_id) * (depth / self.depth))
            return value
    
    def _evaluate_state(self, env, agent_id):
        """Evaluate state for agent."""
        state = env.get_state()
        pos = state['positions'][agent_id]
        targets = state['targets']
        
        if not targets:
            return 0
        
        min_dist = min(abs(pos[0] - t[0]) + abs(pos[1] - t[1]) for t in targets)
        return -min_dist


class RolloutPlanner(BasePlanner):
    """Rollout-based planner using random or policy-guided rollouts."""
    
    def __init__(self, num_rollouts: int = 100, rollout_depth: int = 10):
        self.num_rollouts = num_rollouts
        self.rollout_depth = rollout_depth
    
    def search(self, env, agent_id: int, action_space_size: int) -> np.ndarray:
        """Monte Carlo rollouts to estimate action values."""
        action_values = np.zeros(action_space_size)
        action_counts = np.zeros(action_space_size)
        
        for action in range(min(action_space_size, 4)):
            for _ in range(self.num_rollouts // action_space_size):
                value = self._rollout(env, agent_id, action)
                action_values[action] += value
                action_counts[action] += 1
        
        with np.errstate(divide='ignore', invalid='ignore'):
            q_values = np.divide(action_values, action_counts, 
                                out=np.zeros_like(action_values), 
                                where=action_counts != 0)
        
        q_max = q_values.max()
        exp_q = np.exp(q_values - q_max)
        action_probs = exp_q / exp_q.sum()
        
        return action_probs
    
    def _rollout(self, env, agent_id, initial_action):
        """Perform a random rollout from given state."""
        total_reward = 0
        discount = 1.0
        
        # Take initial action

        for step in range(self.rollout_depth):
            reward = np.random.randn() * 0.1  # Random reward
            total_reward += discount * reward
            discount *= 0.99
        
        return total_reward


register_planner('mcts', MCTSPlanner)
register_planner('bfs', BFSPlanner)
register_planner('minimax', MinimaxPlanner)
register_planner('rollout', RolloutPlanner)