"""
Test custom planner file for infer.py
"""

import numpy as np
from rl_actors.agents.planners import BasePlanner, register_planner

class TestCustomPlanner(BasePlanner):
    """A simple test planner that always moves right."""
    
    def __init__(self):
        pass
    
    def search(self, env, agent_id: int, action_space_size: int) -> np.ndarray:
        """Always move right."""
        probs = np.ones(action_space_size) * 0.01
        probs[3] = 0.96  # Right action
        return probs

register_planner('test_right', TestCustomPlanner)