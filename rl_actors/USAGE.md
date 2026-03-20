# Usage Guide - RL Actors

## Installation

```bash
pip install -r requirements.txt
```


### Basic Training

```bash
python train.py
```

This will start training with default parameters:
- 24x24 grid
- 2 good agents, 2 bad agents
- 6 targets
- 100 max steps per episode
- 720p video output at 30FPS

### Advanced Training Options

```bash
python train.py --grid-size 32 --num-good 3 --num-bad 2 --num-targets 8

python train.py --max-steps 150 --mcts-sims 100 --batch-size 128

python train.py --res 1080  # For 1080p output
python train.py --res 480   # For 480p output

WANDB_PROJECT=rl-actors WANDB_ENTITY=your-entity python train.py --wandb
```

### Training Outputs

Results are saved in timestamped directories:
```
runs/train/YYYYMMDD-HHMMSS/
├── checkpoints/           # Model checkpoints
│   ├── latest.pt          # Most recent checkpoint
│   └── best.pt            # Best performing checkpoint
├── episodes/              # Episode data in JSON format
├── animations/            # MP4 recordings of episodes
│   ├── train-ep-0001.mp4
│   └── train-ep-0002.mp4
└── logs/                  # TensorBoard logs
```

## 🔍 Inference

### Basic Inference

```bash
python infer.py --checkpoint runs/train/YYYYMMDD-HHMMSS/checkpoints/latest.pt
```

### Planner Swapping

```bash
python infer.py --checkpoint latest.pt --planner bfs
python infer.py --checkpoint latest.pt --planner dp
python infer.py --checkpoint latest.pt --planner cp
python infer.py --checkpoint latest.pt --planner minimax
python infer.py --checkpoint latest.pt --planner rollout
```

### Inference Options

```bash
python infer.py --checkpoint latest.pt --episodes 50

# Change video resolution
python infer.py --checkpoint latest.pt --res 1080

# Enable live visualization (if raylib available)
python infer.py --checkpoint latest.pt --raylib
```

### Inference Outputs

Results are saved in timestamped directories:
```
runs/inference/YYYYMMDD-HHMMSS/
├── episodes/              # Episode data in JSON format
├── animations/            # MP4 recordings of episodes
│   ├── infer-ep-0001.mp4
│   └── infer-ep-0002.mp4
└── metrics.json           # Performance metrics
```

##  Configuration Parameters

### Environment Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--grid-size` | 24 | Grid dimensions (max 64) |
| `--num-good` | 2 | Number of good agents |
| `--num-bad` | 2 | Number of bad agents |
| `--num-targets` | 6 | Number of targets |
| `--max-steps` | 100 | Maximum steps per episode |

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--mcts-sims` | 50 | MCTS simulations per move |
| `--batch-size` | 64 | Training batch size |
| `--save-every` | 1 | Save frequency (episodes) |

### Video Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--res` | 720 | Video resolution (480/720/1080) |
| `--fps` | 30 | Frames per second |

## ▶️ Watching Videos

All episodes are automatically recorded as MP4 files:

```bash
# On Linux/Mac
vlc runs/train/YYYYMMDD-HHMMSS/animations/train-ep-0001.mp4

# On Windows
start runs/train/YYYYMMDD-HHMMSS/animations/train-ep-0001.mp4
```

## 📊 Wandb Integration

To enable wandb logging:

```bash
export WANDB_PROJECT=rl-actors
export WANDB_ENTITY=your-entity
python train.py --wandb
```

## 🛠️ Troubleshooting

### Common Issues

1. **FFmpeg not found**: Install ffmpeg for video export
   ```bash
   # Ubuntu/Debian
   sudo apt install ffmpeg
   
   # macOS
   brew install ffmpeg
   
   # Windows
   # Download from https://ffmpeg.org/download.html
   ```

2. **CUDA out of memory**: Reduce batch size
   ```bash
   python train.py --batch-size 32
   ```

3. **Module not found**: Ensure requirements are installed
   ```bash
   pip install -r requirements.txt
   ```

### Performance Tips

- Use GPU for faster training: Ensure CUDA is properly configured
- Reduce grid size for quicker iterations
- Lower MCTS simulations for faster episodes
- Use smaller batch sizes for limited memory

For development details, see [DEV.md](DEV.md).