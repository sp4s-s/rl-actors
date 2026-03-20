#!/usr/bin/env python3
"""
GPU Performance Test for RL Actors
Measures GPU utilization and training throughput.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import time
from rl_actors.trainer.train_loop import MuZeroTrainer

def benchmark_gpu():
    
    print("RL Actors - GPU Performance Benchmark")
    print("-"*70)
    
    if not torch.cuda.is_available():
        print("\n❌ No GPU available. Cannot run benchmark.")
        return
    
    print(f"\nGPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"PyTorch: {torch.__version__}")
    
    configs = [
        {"name": "Baseline (CPU-like)", "batch_size": 64, "amp": False, "compile": False},
        {"name": "GPU Basic", "batch_size": 512, "amp": False, "compile": False},
        {"name": "GPU + AMP", "batch_size": 512, "amp": True, "compile": False},
        {"name": "GPU + Compile", "batch_size": 512, "amp": False, "compile": True},
        {"name": "GPU + AMP + Compile (Optimal)", "batch_size": 512, "amp": True, "compile": True},
    ]
    
    results = []
    
    for config in configs:
        print()
        print(f"Testing: {config['name']}")
        print(f"{'-'*70}")
        
        trainer = MuZeroTrainer(
            grid_size=12,  # Smaller for quick testing
            num_good=2,
            num_bad=2,
            num_targets=3,
            max_steps=50,
            mcts_sims=10,  # Reduced for speed
            batch_size=config['batch_size'],
            lr=0.001,
            device='cuda',
            save_every=100,
            grad_accum_steps=2,
            use_amp=config['amp'],
            compile_model=config['compile'],
        )
        
        start_time = time.time()
        torch.cuda.synchronize()
        
        trainer.train(num_episodes=10)
        
        torch.cuda.synchronize()
        end_time = time.time()
        
        elapsed = end_time - start_time
        episodes_per_sec = 10 / elapsed
        
        if trainer.gpu_util_history:
            avg_util = sum(trainer.gpu_util_history) / len(trainer.gpu_util_history)
        else:
            avg_util = 0
        
        results.append({
            'name': config['name'],
            'time': elapsed,
            'eps_per_sec': episodes_per_sec,
            'gpu_util': avg_util,
        })
        
        print(f"\n✓ Completed in {elapsed:.1f}s")
        print(f"  Throughput: {episodes_per_sec:.2f} episodes/sec")
        print(f"  Avg GPU Util: {avg_util:.1f}%")
        
        del trainer
        torch.cuda.empty_cache()
    
    print(f"\n{'='*70}")
    print("Summary")
    print(f"{'='*70}")
    print(f"{'Configuration':<35} {'Time':<10} {'Throughput':<15} {'GPU Util'}")
    print(f"{'-'*70}")
    
    baseline_eps = results[0]['eps_per_sec'] if results else 1
    
    for r in results:
        speedup = r['eps_per_sec'] / baseline_eps
        print(f"{r['name']:<35} {r['time']:<10.1f} {r['eps_per_sec']:<15.2f} {r['gpu_util']:>6.1f}%")
        print(f"  Speedup: {speedup:.2f}x")
        print()
    
    print(f"{'_'*70}")
    print("\n💡 Recommendations:")
    print("  1. Use --amp for 2x speedup on modern GPUs")
    print("  2. Use --compile for PyTorch 2.0+ (significant speedup)")
    print("  3. Increase --batch-size until GPU utilization >90%")
    print("  4. Use --grad-accum if you increase batch size")
    print(f"{'='*70}")

if __name__ == '__main__':
    benchmark_gpu()