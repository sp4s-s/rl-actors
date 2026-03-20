import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from rl_actors.env.grid_env import GridEnvironment
from rl_actors.ui.renderer import GridRenderer
import numpy as np

def test_environment():
    print("Testing Environment")
    print("="*60)
    
    env = GridEnvironment(
        grid_size=12,  
        num_good=2,
        num_bad=2,
        num_targets=4,
        max_steps=50
    )
    
    obs = env.reset(seed=42)
    done = False
    step = 0
    total_reward = [0.0] * env.num_agents
    
    print(f"Grid size: {env.grid_size}x{env.grid_size}")
    print(f"Agents: {env.num_agents}")
    print(f"Targets: {env.num_targets}")
    print()
    
    while not done and step < 50:
        actions = [np.random.randint(0, env.action_space_size) for _ in range(env.num_agents)]
        
        obs, rewards, done, info = env.step(actions)
        
        for i, r in enumerate(rewards):
            total_reward[i] += r
        
        step += 1
    
    print(f"Episode completed in {step} steps")
    print(f"Remaining targets: {env.remaining_targets}")
    print(f"Total rewards: {total_reward}")
    print(f"Episode history length: {len(env.history)}")
    print("✓ Environment test passed!")
    return env

def test_rendering(env):
    """Test video rendering."""
    print("\n" + "="*60)
    print("Testing Video Rendering")
    print("="*60)
    
    renderer = GridRenderer(grid_size=env.grid_size, resolution=480, fps=30)
    
    output_path = "demo_output.mp4"
    
    print(f"Rendering episode to {output_path}...")
    print("(This may take a moment...)")
    
    try:
        renderer.render_episode(env.history, output_path, title="Demo Episode")
        print(f"✓ Video saved to {output_path}")
    except Exception as e:
        print(f"✗ Rendering failed: {e}")
        print("  Make sure ffmpeg is installed:")
        print("  - macOS: brew install ffmpeg")
        print("  - Ubuntu: sudo apt install ffmpeg")

def test_network():
    print("\n" + "="*60)
    print("Testing MuZero Network")
    print("="*60)
    
    import torch
    from rl_actors.agents.network import MuZeroNetwork
    
    grid_size = 12
    observation_shape = (5, grid_size, grid_size)
    num_actions = 5
    
    network = MuZeroNetwork(
        observation_shape=observation_shape,
        num_actions=num_actions,
        num_blocks=2, 
        num_channels=32
    )
    
    batch_size = 2
    obs = torch.randn(batch_size, *observation_shape)
    
    with torch.no_grad():
        output = network.initial_inference(obs)
    
    print(f"Input shape: {obs.shape}")
    print(f"Hidden state shape: {output['hidden_state'].shape}")
    print(f"Policy shape: {output['policy'].shape}")
    print(f"Value shape: {output['value'].shape}")
    print(f"Reward shape: {output['reward'].shape}")
    print("✓ Network test passed!")

def test_planners():
    """Test alternative planners."""
    print("\n" + "="*60)
    print("Testing Planners")
    print("="*60)
    
    from rl_actors.agents.mcts import BFSPlanner, MinimaxPlanner, RolloutPlanner
    
    env = GridEnvironment(grid_size=10, num_good=1, num_bad=1, num_targets=2)
    env.reset(seed=42)
    
    planners = {
        'BFS': BFSPlanner(),
        'Minimax': MinimaxPlanner(),
        'Rollout': RolloutPlanner()
    }
    
    for name, planner in planners.items():
        try:
            action_probs = planner.search(env, agent_id=0, action_space_size=5)
            print(f"{name}: ✓ (output shape: {action_probs.shape})")
        except Exception as e:
            print(f"{name}: ✗ ({e})")

def main():
    print("RL Actors - Demo/Test Script")
    print("-"*60)
    print()
    
    try:
        env = test_environment()
        
        test_rendering(env)
        
        test_network()
        
        test_planners()
        
        print("\n" + "~"*60)
        print("All tests completed!")
        print("="*60)
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()