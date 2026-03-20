import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ResidualBlock(nn.Module):
    """Residual block for MuZero representation network."""
    
    def __init__(self, num_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(num_channels)
        self.conv2 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(num_channels)
    
    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x += residual
        return F.relu(x)

class RepresentationNetwork(nn.Module):
    """Encodes observation into hidden state."""
    
    def __init__(self, observation_shape, num_blocks=4, num_channels=64):
        super().__init__()
        self.observation_shape = observation_shape
        self.num_channels = num_channels
        
        self.conv = nn.Conv2d(
            observation_shape[0], 
            num_channels, 
            kernel_size=3, 
            padding=1, 
            bias=False
        )
        self.bn = nn.BatchNorm2d(num_channels)
        
        self.res_blocks = nn.ModuleList([
            ResidualBlock(num_channels) for _ in range(num_blocks)
        ])
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        
        for block in self.res_blocks:
            x = block(x)
        
        return x

class DynamicsNetwork(nn.Module):
    """Predicts next hidden state given current state and action."""
    
    def __init__(self, num_actions, num_blocks=4, num_channels=64):
        super().__init__()
        self.num_channels = num_channels
        self.num_actions = num_actions
        
        self.conv = nn.Conv2d(
            num_channels + num_actions,
            num_channels,
            kernel_size=3,
            padding=1,
            bias=False
        )
        self.bn = nn.BatchNorm2d(num_channels)
        
        self.res_blocks = nn.ModuleList([
            ResidualBlock(num_channels) for _ in range(num_blocks)
        ])
        
        self.reward_conv = nn.Conv2d(num_channels, 1, kernel_size=1)
        self.reward_fc1 = nn.Linear(1, 32)
        self.reward_fc2 = nn.Linear(32, 1)
    
    def forward(self, hidden_state, action):
        batch_size = hidden_state.shape[0]
        height, width = hidden_state.shape[2], hidden_state.shape[3]
        
        action_one_hot = torch.zeros(batch_size, self.num_actions, height, width, 
                                      device=hidden_state.device, dtype=hidden_state.dtype)
        action_one_hot.scatter_(1, action.view(batch_size, 1, 1, 1).expand(batch_size, 1, height, width), 1)
        
        x = torch.cat([hidden_state, action_one_hot], dim=1)
        
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        
        for block in self.res_blocks:
            x = block(x)
        
        reward = self.reward_conv(x)
        reward = F.adaptive_avg_pool2d(reward, 1).view(batch_size, -1)
        reward = F.relu(self.reward_fc1(reward))
        reward = self.reward_fc2(reward)
        
        return x, reward.squeeze(-1)

class PredictionNetwork(nn.Module):
    """Predicts policy and value from hidden state."""
    
    def __init__(self, num_actions, num_blocks=2, num_channels=64, support_size=601):
        super().__init__()
        self.num_channels = num_channels
        self.num_actions = num_actions
        self.support_size = support_size
        
        self.res_blocks = nn.ModuleList([
            ResidualBlock(num_channels) for _ in range(num_blocks)
        ])
        
        self.policy_conv = nn.Conv2d(num_channels, 2, kernel_size=1)
        self.policy_fc = nn.Linear(2 * 1, num_actions)
        
        self.value_conv = nn.Conv2d(num_channels, 1, kernel_size=1)
        self.value_fc1 = nn.Linear(1, 256)
        self.value_fc2 = nn.Linear(256, support_size)
    
    def forward(self, hidden_state):
        x = hidden_state
        
        for block in self.res_blocks:
            x = block(x)
        
        policy = self.policy_conv(x)
        policy = F.adaptive_avg_pool2d(policy, 1).view(x.shape[0], -1)
        policy = self.policy_fc(policy)
        policy = F.log_softmax(policy, dim=1)
        
        value = self.value_conv(x)
        value = F.adaptive_avg_pool2d(value, 1).view(x.shape[0], -1)
        value = F.relu(self.value_fc1(value))
        value = self.value_fc2(value)
        value = F.log_softmax(value, dim=1)
        
        return policy, value

class MuZeroNetwork(nn.Module):
    """Complete MuZero network with representation, dynamics, and prediction."""
    
    def __init__(self, observation_shape, num_actions, num_blocks=4, num_channels=64):
        super().__init__()
        self.observation_shape = observation_shape
        self.num_actions = num_actions
        self.num_channels = num_channels
        
        self.representation = RepresentationNetwork(observation_shape, num_blocks, num_channels)
        self.dynamics = DynamicsNetwork(num_actions, num_blocks, num_channels)
        self.prediction = PredictionNetwork(num_actions, num_blocks // 2, num_channels)
        
        self.value_support = torch.arange(-300, 301, dtype=torch.float32)
    
    def initial_inference(self, observation):
        """Initial inference from observation."""
        hidden_state = self.representation(observation)
        policy, value = self.prediction(hidden_state)
        
        return {
            'hidden_state': hidden_state,
            'policy': policy,
            'value': value,
            'reward': torch.zeros(observation.shape[0], device=observation.device)
        }
    
    def recurrent_inference(self, hidden_state, action):
        """Recurrent inference from hidden state and action."""
        next_hidden_state, reward = self.dynamics(hidden_state, action)
        policy, value = self.prediction(next_hidden_state)
        
        return {
            'hidden_state': next_hidden_state,
            'policy': policy,
            'value': value,
            'reward': reward
        }
    
    def value_to_scalar(self, value_logits):
        """Convert distributional value to scalar."""
        value_probs = torch.exp(value_logits)
        device = value_probs.device
        support = self.value_support.to(device)
        return torch.sum(value_probs * support, dim=1)
    
    def scalar_to_support(self, scalar):
        """Convert scalar value to distributional support."""
        scalar = torch.clamp(scalar, -300, 300)
        floor = torch.floor(scalar)
        prob = scalar - floor
        
        support = torch.zeros(scalar.shape[0], 601, device=scalar.device)
        floor_idx = (floor + 300).long()
        ceil_idx = floor_idx + 1
        
        support.scatter_(1, floor_idx.unsqueeze(1), (1 - prob).unsqueeze(1))
        support.scatter_(1, torch.clamp(ceil_idx, 0, 600).unsqueeze(1), prob.unsqueeze(1))
        
        return support