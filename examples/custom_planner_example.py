"""
Example: Creating and Using Custom Planners

This example demonstrates how to:
1. Create a custom planner by inheriting from BasePlanner
2. Register the planner with the planner registry
3. Use the custom planner for inference
4. Handle invalid planner errors
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from rl_actors.agents.planners import BasePlanner, register_planner, get_planner, list_planners
from rl_actors.env.grid_env import GridEnvironment

class MyCustomPlanner(BasePlanner):
    """
    A custom planner that moves toward targets while avoiding walls.
    
    This is a simple example showing the minimum required implementation.
    """
    
    def __init__(self, target_weight: float = 1.0, exploration: float = 0.1):
        """
        Initialize the planner.
        
        Args:
            target_weight: How much to prioritize reaching targets
            exploration: Probability of random exploration
        """
        self.target_weight = target_weight
        self.exploration = exploration
    
    def search(self, env, agent_id: int, action_space_size: int) -> np.ndarray:
        """
        Plan the next action.
        
        Args:
            env: The GridEnvironment instance
            agent_id: ID of the agent to control
            action_space_size: Number of possible actions (usually 5)
            
        Returns:
            Probability distribution over actions (numpy array of shape (action_space_size,))
        """
        state = env.get_state()
        pos = state['positions'][agent_id]
        targets = state['targets']
        grid = state['grid']
        
        if not targets:
            return np.ones(action_space_size) / action_space_size
        
        action_scores = np.zeros(action_space_size)
        
        for action in range(action_space_size):
            next_pos = self._get_next_position(pos, action)
            
            x, y = next_pos
            if x < 0 or x >= env.grid_size or y < 0 or y >= env.grid_size:
                action_scores[action] = -1000  # Invalid move
            elif grid[y, x] == 1:  # Wall
                action_scores[action] = -1000  # Hit wall
            else:
                min_dist = min(abs(next_pos[0] - t[0]) + abs(next_pos[1] - t[1]) 
                              for t in targets)
                action_scores[action] = -min_dist * self.target_weight
        
        exp_scores = np.exp(action_scores - np.max(action_scores))
        probs = exp_scores / exp_scores.sum()
        
        probs = (1 - self.exploration) * probs + self.exploration * np.ones(action_space_size) / action_space_size
        
        return probs
    
    def _get_next_position(self, pos, action):
        """Calculate next position given action."""
        x, y = pos
        if action == 0:    # Up
            return (x, y - 1)
        elif action == 1:  # Down
            return (x, y + 1)
        elif action == 2:  # Left
            return (x - 1, y)
        elif action == 3:  # Right
            return (x + 1, y)
        else:              # Stay
            return pos


class LearningPlanner(BasePlanner):
    """
    A more advanced planner that learns from experience within an episode.
    
    This shows how to use the reset() method and maintain state.
    """
    
    def __init__(self, learning_rate: float = 0.1):
        self.learning_rate = learning_rate
        self.action_values = None
        self.visit_counts = None
    
    def reset(self):
        """Called at the start of each episode."""
        self.action_values = None
        self.visit_counts = None
    
    def search(self, env, agent_id: int, action_space_size: int) -> np.ndarray:
        """Plan with simple value learning."""
        state = env.get_state()
        pos = state['positions'][agent_id]
        
        if self.action_values is None:
            self.action_values = np.zeros(action_space_size)
            self.visit_counts = np.zeros(action_space_size)
        
        action_rewards = np.zeros(action_space_size)
        
        for action in range(action_space_size):
            next_pos = self._get_next_position(pos, action)
            x, y = next_pos
            
            if (x < 0 or x >= env.grid_size or y < 0 or y >= env.grid_size or 
                state['grid'][y, x] == 1):
                action_rewards[action] = -10
            elif next_pos in state['targets']:
                action_rewards[action] = 10  # Reached target!
            else:
                min_dist = min(abs(next_pos[0] - t[0]) + abs(next_pos[1] - t[1]) 
                              for t in state['targets']) if state['targets'] else 0
                action_rewards[action] = -min_dist
        
        for action in range(action_space_size):
            self.visit_counts[action] += 1
            # Incremental average
            self.action_values[action] += (action_rewards[action] - self.action_values[action]) / self.visit_counts[action]
        
        epsilon = 0.2
        best_action = np.argmax(self.action_values)
        
        probs = np.ones(action_space_size) * epsilon / action_space_size
        probs[best_action] += (1 - epsilon)
        
        return probs
    
    def _get_next_position(self, pos, action):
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
        return pos


def example_register_and_use():
    """Demonstrate how to register and use custom planners."""
    
    print("="*70)
    print("Example: Registering and Using Custom Planners")
    print("="*70)
    print()
    
    print("Available planners BEFORE registration:")
    planners = list_planners()
    for p in planners:
        print(f"  - {p}")
    print()
    
    print("Registering custom planners...")
    register_planner('my_custom', MyCustomPlanner)
    register_planner('learning', LearningPlanner)
    print("✓ Custom planners registered!")
    print()
    
    print("Available planners AFTER registration:")
    planners = list_planners()
    for p in planners:
        print(f"  - {p}")
    print()
    
    print("Creating environment...")
    env = GridEnvironment(
        grid_size=12,
        num_good=1,
        num_bad=1,
        num_targets=3,
        max_steps=30
    )
    env.reset(seed=42)
    print("✓ Environment created")
    print()
    
    print("Using custom planner 'my_custom'...")
    planner = get_planner('my_custom', target_weight=2.0, exploration=0.05)
    
    action_probs = planner.search(env, agent_id=0, action_space_size=5)
    print(f"Action probabilities: {action_probs}")
    print(f"Selected action: {np.argmax(action_probs)}")
    print()


def example_error_handling():
    """Demonstrate error handling for invalid planners."""
    
    print("="*70)
    print("Example: Error Handling for Invalid Planners")
    print("="*70)
    print()
    
    print("Attempting to get invalid planner 'nonexistent'...")
    try:
        planner = get_planner('nonexistent')
    except ValueError as e:
        print(f"✓ Caught expected error:")
        print(f"  {e}")
    print()
    
    print("Attempting to register invalid planner class...")
    try:
        class InvalidPlanner:
            pass
        register_planner('invalid', InvalidPlanner)
    except TypeError as e:
        print(f"✓ Caught expected error:")
        print(f"  {e}")
    print()


def example_inference_with_custom():
    """Show how to use custom planner in actual inference."""
    
    print("="*70)
    print("Example: Using Custom Planner for Inference")
    print("="*70)
    print()
    
    register_planner('my_custom', MyCustomPlanner, override=True)
    
    env = GridEnvironment(grid_size=10, num_good=1, num_bad=0, num_targets=2, max_steps=20)
    obs = env.reset(seed=42)
    
    planner = get_planner('my_custom', target_weight=1.5)
    
    print("Running episode with custom planner...")
    done = False
    step = 0
    total_reward = 0
    
    while not done and step < 20:
        action_probs = planner.search(env, agent_id=0, action_space_size=5)
        action = np.argmax(action_probs)
        
        obs, rewards, done, info = env.step([action])
        total_reward += rewards[0]
        step += 1
    
    print(f"✓ Episode complete: {step} steps, total reward: {total_reward:.2f}")
    print(f"  Remaining targets: {env.remaining_targets}")

if __name__ == '__main__':
    print("\n" + "="*70)
    print("Custom Planner Examples for RL Actors")
    print("="*70)
    print()
    
    # Run all examples
    example_register_and_use()
    print()
    
    example_error_handling()
    print()
    
    example_inference_with_custom()
    print()
    
    print("="*70)
    print("All examples completed!")
    print("="*70)
    print()
    print("To use your custom planner in inference:")
    print("  1. Create a Python file with your planner class")
    print("  2. Register it: register_planner('my_planner', MyPlanner)")
    print("  3. Run inference: python infer.py --planner my_planner ...")