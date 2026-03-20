import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, FFMpegWriter
import os
from typing import List, Dict, Tuple, Optional

class GridRenderer:
    """Renders grid environment as MP4 animations."""
    
    COLORS = {
        'empty': '#FFFFFF',
        'wall': '#333333',
        'target': '#FFD700',
        'good_agent': '#32CD32',
        'bad_agent': '#FF4500',
        'good_agent_reached': '#90EE90',
        'grid_lines': '#CCCCCC'
    }
    
    RESOLUTIONS = {
        480: (854, 480),
        720: (1280, 720),
        1080: (1920, 1080)
    }
    
    def __init__(self, grid_size: int = 24, resolution: int = 720, fps: int = 30):
        self.grid_size = grid_size
        self.resolution = self.RESOLUTIONS.get(resolution, (1280, 720))
        self.fps = fps
        
        self.cell_size = min(
            self.resolution[0] // (grid_size + 2),
            self.resolution[1] // (grid_size + 2)
        )
        
        self.canvas_width = self.cell_size * (grid_size + 2)
        self.canvas_height = self.cell_size * (grid_size + 2)
    
    def render_episode(self, history: List[Dict], output_path: str, title: str = "Episode"):
        """
        Render episode history as MP4 video.
        
        Args:
            history: List of state dictionaries from environment
            output_path: Path to save MP4 file
            title: Video title
        """
        if not history:
            print("Warning: Empty history, skipping render")
            return
        
        fig, ax = plt.subplots(figsize=(self.canvas_width / 100, self.canvas_height / 100), dpi=100)
        ax.set_xlim(0, self.canvas_width)
        ax.set_ylim(0, self.canvas_height)
        ax.set_aspect('equal')
        ax.axis('off')
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        offset_x = (self.canvas_width - self.cell_size * self.grid_size) / 2
        offset_y = (self.canvas_height - self.cell_size * self.grid_size) / 2
        
        def draw_frame(frame_idx):
            ax.clear()
            ax.set_xlim(0, self.canvas_width)
            ax.set_ylim(0, self.canvas_height)
            ax.set_aspect('equal')
            ax.axis('off')
            
            if frame_idx >= len(history):
                frame_idx = len(history) - 1
            
            state = history[frame_idx]
            
            for y in range(self.grid_size):
                for x in range(self.grid_size):
                    cell_x = offset_x + x * self.cell_size
                    cell_y = offset_y + (self.grid_size - 1 - y) * self.cell_size
                    
                    cell_type = state['grid'][y, x]
                    if cell_type == 1:  # Wall
                        color = self.COLORS['wall']
                    else:
                        color = self.COLORS['empty']
                    
                    rect = patches.Rectangle(
                        (cell_x, cell_y),
                        self.cell_size,
                        self.cell_size,
                        linewidth=1,
                        edgecolor=self.COLORS['grid_lines'],
                        facecolor=color
                    )
                    ax.add_patch(rect)
            
            for target_pos in state['targets']:
                x, y = target_pos
                cell_x = offset_x + x * self.cell_size
                cell_y = offset_y + (self.grid_size - 1 - y) * self.cell_size
                
                star = patches.RegularPolygon(
                    (cell_x + self.cell_size/2, cell_y + self.cell_size/2),
                    numVertices=5,
                    radius=self.cell_size * 0.35,
                    orientation=np.pi/2,
                    facecolor=self.COLORS['target'],
                    edgecolor='black',
                    linewidth=1
                )
                ax.add_patch(star)
            
            for agent_pos, role in state['agents']:
                x, y = agent_pos
                cell_x = offset_x + x * self.cell_size
                cell_y = offset_y + (self.grid_size - 1 - y) * self.cell_size
                
                if role == 'good':
                    color = self.COLORS['good_agent']
                else:
                    color = self.COLORS['bad_agent']
                
                circle = patches.Circle(
                    (cell_x + self.cell_size/2, cell_y + self.cell_size/2),
                    radius=self.cell_size * 0.4,
                    facecolor=color,
                    edgecolor='black',
                    linewidth=2
                )
                ax.add_patch(circle)
                
                if role == 'good':
                    symbol = 'G'
                else:
                    symbol = 'B'
                
                ax.text(
                    cell_x + self.cell_size/2,
                    cell_y + self.cell_size/2,
                    symbol,
                    ha='center',
                    va='center',
                    fontsize=self.cell_size * 0.3,
                    fontweight='bold',
                    color='white'
                )
            
            status_text = f"Step: {state['step_count']} | Remaining Targets: {state['remaining_targets']}"
            ax.text(
                self.canvas_width / 2,
                self.canvas_height - 10,
                status_text,
                ha='center',
                va='top',
                fontsize=12,
                fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
            )
            
            return []
        
        anim = FuncAnimation(
            fig,
            draw_frame,
            frames=len(history),
            interval=1000 / self.fps,
            blit=False,
            repeat=False
        )
        
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        writer = FFMpegWriter(
            fps=self.fps,
            metadata=dict(artist='RL Actors'),
            bitrate=5000
        )
        
        try:
            anim.save(output_path, writer=writer)
            print(f"Saved video to {output_path}")
        except Exception as e:
            print(f"Error saving video: {e}")
            print("Make sure ffmpeg is installed on your system")
        finally:
            plt.close(fig)
    
    def render_single_frame(self, state: Dict, output_path: str):
        """Render a single frame as image."""
        fig, ax = plt.subplots(figsize=(self.canvas_width / 100, self.canvas_height / 100), dpi=100)
        
        offset_x = (self.canvas_width - self.cell_size * self.grid_size) / 2
        offset_y = (self.canvas_height - self.cell_size * self.grid_size) / 2
        
        # Draw grid (simplified - full implementation would mirror draw_frame)
        ax.set_xlim(0, self.canvas_width)
        ax.set_ylim(0, self.canvas_height)
        ax.axis('off')
        
        plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
        plt.close(fig)


class LiveVisualizer:
    """Real-time visualization using matplotlib (non-blocking)."""
    
    def __init__(self, grid_size: int = 24):
        self.grid_size = grid_size
        self.fig = None
        self.ax = None
        self.initialized = False
    
    def init(self):
        """Initialize visualization window."""
        plt.ion()  # Interactive mode
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.initialized = True
    
    def update(self, state: Dict):
        """Update visualization with current state."""
        if not self.initialized:
            self.init()
        
        self.ax.clear()
        
        grid_display = np.zeros((self.grid_size, self.grid_size), dtype=str)
        grid_display[:] = '.'
        
        for y in range(self.grid_size):
            for x in range(self.grid_size):
                if state['grid'][y, x] == 1:
                    grid_display[y, x] = '#'
        
        for tx, ty in state['targets']:
            grid_display[ty, tx] = 'T'
        
        for (ax_pos, role) in state['agents']:
            x, y = ax_pos
            if role == 'good':
                grid_display[y, x] = 'G'
            else:
                grid_display[y, x] = 'B'
        
        display_str = '\n'.join(' '.join(row) for row in grid_display)
        self.ax.text(0.5, 0.5, display_str, 
                    family='monospace', fontsize=8,
                    ha='center', va='center')
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(0, 1)
        self.ax.axis('off')
        
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
    
    def close(self):
        """Close visualization window."""
        if self.initialized:
            plt.ioff()
            plt.close(self.fig)
            self.initialized = False