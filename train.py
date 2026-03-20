"""
Training script for RL Actors - Multi-Agent Hidden-Role Grid World with MuZero.
Optimized for 98% GPU utilization on single GPU.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from rl_actors.trainer.train_loop import MuZeroTrainer
from rl_actors.storage.saver import Saver

def parse_args():
    parser = argparse.ArgumentParser(
        description='Train MuZero on Multi-Agent Hidden-Role Grid World (GPU Optimized)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
GPU Optimization Tips:
  1. Use --device cuda (default) for GPU training
  2. Increase --batch-size for better GPU utilization (default: 512)
  3. Use --compile for PyTorch 2.0+ compilation (major speedup)
  4. Use --amp for mixed precision training (2x faster on modern GPUs)
  5. Adjust --grad-accum based on GPU memory

Examples:
  # Standard training on GPU
  python train.py --device cuda --episodes 10000
  
  # Maximum GPU utilization
  python train.py --device cuda --batch-size 1024 --compile --amp --episodes 10000
  
  # If OOM (Out of Memory), reduce batch size
  python train.py --device cuda --batch-size 256 --grad-accum 2
        """
    )
    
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
    
    parser.add_argument('--episodes', type=int, default=1000,
                       help='Number of training episodes (default: 1000)')
    parser.add_argument('--mcts-sims', type=int, default=50,
                       help='MCTS simulations per move (default: 50)')
    parser.add_argument('--batch-size', type=int, default=512,
                       help='Training batch size (default: 512). Increase for better GPU util.')
    parser.add_argument('--grad-accum', type=int, default=4,
                       help='Gradient accumulation steps (default: 4). Effective batch = batch * grad_accum')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (default: cuda). Use cpu if no GPU available.')
    parser.add_argument('--amp', action='store_true', default=True,
                       help='Use mixed precision training (default: True). 2x faster on modern GPUs.')
    parser.add_argument('--no-amp', action='store_true',
                       help='Disable mixed precision training')
    parser.add_argument('--compile', action='store_true', default=True,
                       help='Compile model with torch.compile() for PyTorch 2.0+ (default: True)')
    parser.add_argument('--no-compile', action='store_true',
                       help='Disable model compilation')
    
    parser.add_argument('--res', type=int, default=720, choices=[480, 720, 1080],
                       help='Video resolution (default: 720)')
    parser.add_argument('--fps', type=int, default=30,
                       help='Video frame rate (default: 30)')
    parser.add_argument('--save-every', type=int, default=10,
                       help='Save checkpoint every N episodes (default: 10)')
    
    parser.add_argument('--wandb', action='store_true',
                       help='Enable Weights & Biases logging')
    parser.add_argument('--wandb-project', type=str, default='rl-actors',
                       help='Wandb project name')
    
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume from checkpoint path')
    
    return parser.parse_args()

def check_gpu():
    """Check GPU availability and print info."""
    if torch.cuda.is_available():
        print("="*70)
        print("GPU Information")
        print("="*70)
        print(f"PyTorch Version: {torch.__version__}")
        print(f"CUDA Available: {torch.cuda.is_available()}")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"GPU Count: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"\nGPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"  Total Memory: {props.total_memory / 1e9:.1f} GB")
            print(f"  Compute Capability: {props.major}.{props.minor}")
            print(f"  Multi-Processor Count: {props.multi_processor_count}")
        
        if hasattr(torch, 'compile'):
            print("\n✓ PyTorch 2.0+ detected - torch.compile() available")
        
        print("="*70)
        return True
    else:
        print("="*70)
        print("WARNING: No GPU detected. Training will be slow on CPU.")
        print("="*70)
        return False

def main():
    global torch
    import torch
    
    args = parse_args()
    
    use_amp = args.amp and not args.no_amp
    use_compile = args.compile and not args.no_compile
    
    if args.grid_size > 64:
        print("Warning: Grid size capped at 64")
        args.grid_size = 64
    
    has_gpu = check_gpu()
    
    if args.device == 'cuda' and not has_gpu:
        print("CUDA not available, falling back to CPU")
        args.device = 'cpu'
        use_amp = False
    
    print("\n" + "="*70)
    print("RL Actors - MuZero Training (GPU Optimized)")
    print("="*70)
    print(f"Grid Size: {args.grid_size}x{args.grid_size}")
    print(f"Agents: {args.num_good} good, {args.num_bad} bad")
    print(f"Targets: {args.num_targets}")
    print(f"Max Steps: {args.max_steps}")
    print(f"Episodes: {args.episodes}")
    print(f"MCTS Sims: {args.mcts_sims}")
    print(f"Batch Size: {args.batch_size} (effective: {args.batch_size * args.grad_accum})")
    print(f"Gradient Accumulation: {args.grad_accum}")
    print(f"Device: {args.device}")
    print(f"Mixed Precision (AMP): {use_amp}")
    print(f"Torch Compile: {use_compile}")
    print(f"Resolution: {args.res}p @ {args.fps}fps")
    print("="*70)
    
    if args.device == 'cuda':
        print("\n💡 GPU Optimization Tips:")
        print("  - Monitor GPU utilization with: watch -n 1 nvidia-smi")
        print("  - Target: 95-100% GPU utilization")
        print("  - If utilization is low, increase --batch-size")
        print("  - If OOM, decrease --batch-size or increase --grad-accum")
        print()
    
    trainer = MuZeroTrainer(
        grid_size=args.grid_size,
        num_good=args.num_good,
        num_bad=args.num_bad,
        num_targets=args.num_targets,
        max_steps=args.max_steps,
        mcts_sims=args.mcts_sims,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        save_every=args.save_every,
        grad_accum_steps=args.grad_accum,
        use_amp=use_amp,
        compile_model=use_compile,
    )
    
    if args.resume:
        if os.path.exists(args.resume):
            trainer.load_checkpoint(args.resume)
        else:
            print(f"Warning: Checkpoint not found: {args.resume}")
    
    if args.wandb:
        try:
            import wandb
            wandb.init(project=args.wandb_project, config=vars(args))
            print("✓ Wandb logging enabled")
        except ImportError:
            print("Warning: wandb not installed, skipping logging")
    
    try:
        trainer.train(num_episodes=args.episodes)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    
    saver = Saver()
    run_dir = saver.create_run_directory("train")
    
    if run_dir and saver.checkpoints_dir:
        final_checkpoint_path = os.path.join(saver.checkpoints_dir, "final.pt")
        trainer.save_checkpoint(final_checkpoint_path)
        saver.save_config(vars(args))
        print(f"\nTraining complete! Checkpoints saved to: {run_dir}")
        
        if trainer.gpu_util_history:
            avg_util = sum(trainer.gpu_util_history) / len(trainer.gpu_util_history)
            print(f"Average GPU Utilization: {avg_util:.1f}%")
            if avg_util < 90:
                print("💡 Tip: Increase --batch-size for higher GPU utilization")
    else:
        print("\nTraining complete!")

if __name__ == '__main__':
    main()