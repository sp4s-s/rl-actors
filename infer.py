import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from rl_actors.inference.engine import InferenceEngine
from rl_actors.agents.planners import list_planners

def parse_args():
    parser = argparse.ArgumentParser(
        description='Run inference with trained MuZero model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
                    Examples:
                    python infer.py --checkpoint model.pt
                    
                    python infer.py --checkpoint model.pt --planner bfs
                    
                    python infer.py --checkpoint model.pt --planner my_custom --custom-planner my_planner.py
                    
                    python infer.py --list-planners
        """
    )
    
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to model checkpoint (required unless --list-planners)')
    
    parser.add_argument('--grid-size', type=int, default=24,
                       help='Grid size (default: 24, max: 64)')
    parser.add_argument('--num-good', type=int, default=2,
                       help='Number of good agents (default: 2)')
    parser.add_argument('--num-bad', type=int, default=2,
                       help='Number of bad agents (default: 2)')
    parser.add_argument('--num-targets', type=int, default=6,
                       help='Number of targets (default: 6)')
    parser.add_argument('--max-steps', type=int, default=100,
                       help='Maximum steps per episode (default: 100)')
    
    parser.add_argument('--planner', type=str, default='mcts',
                       help='Planning algorithm (default: mcts). Use --list-planners to see all options.')
    parser.add_argument('--custom-planner', type=str, default=None,
                       help='Python file containing custom planner registration (optional)')
    parser.add_argument('--list-planners', action='store_true',
                       help='List all available planners and exit')
    parser.add_argument('--mcts-sims', type=int, default=50,
                       help='MCTS simulations per move (default: 50)')
    
    parser.add_argument('--episodes', type=int, default=10,
                       help='Number of evaluation episodes (default: 10)')
    
    parser.add_argument('--res', type=int, default=720, choices=[480, 720, 1080],
                       help='Video resolution (default: 720)')
    parser.add_argument('--fps', type=int, default=30,
                       help='Video frame rate (default: 30)')
    parser.add_argument('--no-video', action='store_true',
                       help='Disable video generation')
    
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'],
                       help='Device to use (default: cpu)')
    
    return parser.parse_args()

def load_custom_planners(filepath: str):
    """Load custom planners from a Python file."""
    if not os.path.exists(filepath):
        print(f"Error: Custom planner file not found: {filepath}")
        sys.exit(1)
    
    import importlib.util
    spec = importlib.util.spec_from_file_location("custom_planners", filepath)
    if spec is None or spec.loader is None:
        print(f"Error: Could not load module spec from {filepath}")
        sys.exit(1)
    
    module = importlib.util.module_from_spec(spec)
    
    try:
        spec.loader.exec_module(module)
        print(f"✓ Loaded custom planners from {filepath}")
    except Exception as e:
        print(f"Error loading custom planner file: {e}")
        sys.exit(1)

def main():
    args = parse_args()
    
    if args.custom_planner:
        load_custom_planners(args.custom_planner)
    
    if args.list_planners:
        print("="*60)
        print("Available Planners")
        print("="*60)
        print()
        print("Built-in planners:")
        for planner in sorted(list_planners()):
            print(f"  - {planner}")
        print()
        print("To use a custom planner:")
        print("  1. Create a Python file with your planner class")
        print("  2. Register it: register_planner('name', YourPlannerClass)")
        print("  3. Run: python infer.py --custom-planner your_file.py --planner name")
        print()
        print("See examples/custom_planner_example.py for a complete example.")
        print("="*60)
        return
    
    if not args.checkpoint:
        print("Error: --checkpoint is required (use --list-planners to see available planners)")
        sys.exit(1)
    
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        sys.exit(1)
    
    if args.grid_size > 64:
        print("Warning: Grid size capped at 64")
        args.grid_size = 64
    
    available_planners = list_planners()
    if args.planner not in available_planners:
        print(f"Error: Unknown planner '{args.planner}'")
        print(f"Available planners: {sorted(available_planners)}")
        print(f"Use --list-planners to see all options")
        if not args.custom_planner:
            print(f"\nTo use a custom planner, specify --custom-planner <file.py>")
        sys.exit(1)
    
    print("="*60)
    print("RL Actors - Inference")
    print("="*60)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Grid Size: {args.grid_size}x{args.grid_size}")
    print(f"Agents: {args.num_good} good, {args.num_bad} bad")
    print(f"Targets: {args.num_targets}")
    print(f"Planner: {args.planner.upper()}")
    print(f"Episodes: {args.episodes}")
    print(f"Device: {args.device}")
    print(f"Resolution: {args.res}p @ {args.fps}fps")
    print("="*60)
    
    try:
        engine = InferenceEngine(
            checkpoint_path=args.checkpoint,
            grid_size=args.grid_size,
            num_good=args.num_good,
            num_bad=args.num_bad,
            num_targets=args.num_targets,
            max_steps=args.max_steps,
            planner=args.planner,
            mcts_sims=args.mcts_sims,
            device=args.device,
            resolution=args.res,
            fps=args.fps
        )
    except ValueError as e:
        print(f"Error initializing inference engine: {e}")
        sys.exit(1)
    
    try:
        metrics = engine.run_episodes(
            num_episodes=args.episodes,
            save_animations=not args.no_video
        )
        
        print("\n" + "="*60)
        print("Results")
        print("="*60)
        print(f"Success Rate: {metrics['success_rate']:.2%}")
        print(f"Average Steps: {metrics['avg_steps']:.1f}")
        print(f"Average Total Reward: {metrics['avg_total_reward']:.3f}")
        print(f"Average Good Agent Reward: {metrics['avg_good_reward']:.3f}")
        print(f"Average Bad Agent Reward: {metrics['avg_bad_reward']:.3f}")
        print("="*60)
        
    except KeyboardInterrupt:
        print("\nInference interrupted by user")
    
    print("\nInference complete!")

if __name__ == '__main__':
    main()