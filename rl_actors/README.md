# RL Actors - Multi-Agent Hidden-Role Grid World

## Overview

RL Actors is a multi-agent reinforcement learning environment where agents with hidden roles navigate a grid world. The system features:

- **Good Agents**: Must reach designated targets
- **Bad Agents**: Block good agents from reaching targets
- **Hidden Roles**: Agents don't know each other's roles during gameplay
- **MuZero Training**: State-of-the-art RL algorithm for decision making
- **Multiple Planners**: MCTS, BFS, A*, greedy, and custom planners
- **Custom Planners**: Easy-to-extend planner system with registration
- **Visualizations**: MP4 recordings of all episodes at 30FPS
- **Flexible Configuration**: All parameters adjustable via CLI

##  Key Features

- **Multi-Agent Environment**: 24x24 grid (configurable up to 64x64)
- **Role-Based Gameplay**: Hidden roles with conflicting objectives
- **Advanced RL**: MuZero implementation with MCTS planning
- **Alternative Planners**: Swap between different planning algorithms
- **Custom Planners**: Create and register your own planners
- **High-Quality Videos**: 480p/720p/1080p MP4 export at 30FPS
- **Timestamped Runs**: Automatic organization of training/inference results
- **Cross-Platform**: Works on Colab, VSCode Remote, and local setups
- **Extensible Design**: Easy to add new planners or modify environment


### Installation

```bash
pip install -r requirements.txt
```

### Training

```bash
python train.py --grid-size 24 --num-good 2 --num-bad 2 --num-targets 6
```

### Inference

```bash
# Use built-in planner
python infer.py --checkpoint runs/train/YYYYMMDD-HHMMSS/checkpoints/latest.pt --planner bfs

# List all available planners
python infer.py --list-planners

# Use custom planner from file
python infer.py --checkpoint model.pt --custom-planner my_planner.py --planner my_custom
```

----------------
Create your own planner in 3 simple steps:

```python
# my_planner.py
import numpy as np
from rl_actors.agents.planners import BasePlanner, register_planner

class MyPlanner(BasePlanner):
    def search(self, env, agent_id: int, action_space_size: int) -> np.ndarray:
        #  planning logic here
        # Return: probability distribution over actions
        return np.ones(action_space_size) / action_space_size

register_planner('my_planner', MyPlanner)
```

Then use it:
```bash
python infer.py --checkpoint model.pt --custom-planner my_planner.py --planner my_planner
```

See `examples/custom_planner_example.py` for complete examples including:
- Simple custom planners
- State-based planners
- Error handling
- Registration patterns

### Built-in Planners

- **mcts**: Monte Carlo Tree Search (default, requires trained model)
- **bfs**: Breadth-First Search (shortest path)
- **astar**: A* pathfinding
- **greedy**: Greedy target pursuit
- **heuristic**: Heuristic-based with obstacle avoidance
- **minimax**: Minimax for competitive scenarios
- **rollout**: Monte Carlo rollouts
- **random**: Random action selection
