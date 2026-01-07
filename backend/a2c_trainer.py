"""
A2C (Advantage Actor-Critic) Trainer for Chase-Evade Game
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Callable
import time

from game_env import GameEnv, GameConfig


@dataclass
class TrainingConfig:
    """Training configuration"""
    learning_rate: float = 1e-4  # Lower for stability
    gamma: float = 0.99  # Discount factor
    entropy_coef: float = 0.05  # Higher entropy for exploration
    value_coef: float = 0.5  # Value loss coefficient
    max_grad_norm: float = 0.5  # Gradient clipping
    n_steps: int = 16  # More steps before update
    hidden_size: int = 256  # Larger for complex state (3908 dim)


class SpatialAttention(nn.Module):
    """
    Spatial Attention module for local view.
    Learns to focus on important regions (chaser, apple, obstacles).
    """

    def __init__(self, in_channels: int):
        super().__init__()
        # Attention weight generator
        self.attention_conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=1),  # Single channel attention map
        )

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (batch, channels, H, W)
        Returns:
            attended: weighted features
            attention_weights: (batch, H, W) attention map for visualization
        """
        # Generate attention weights
        attn = self.attention_conv(x)  # (batch, 1, H, W)
        attn_weights = torch.softmax(attn.view(attn.size(0), -1), dim=-1)
        attn_weights = attn_weights.view(attn.size(0), 1, x.size(2), x.size(3))

        # Apply attention
        attended = x * attn_weights

        return attended, attn_weights.squeeze(1)  # (batch, H, W)


class SpatialAttentionActorCritic(nn.Module):
    """
    Actor-Critic with Spatial Attention on local view.
    Outputs attention weights for visualization.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_size: int = 256,
                 view_size: int = 31, n_frames: int = 4):
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        self.view_size = view_size
        self.n_frames = n_frames

        # Position features: 16 per frame (6 pos + 4 dir + 2 dist + 4 border)
        self.pos_dim = 16
        self.spatial_dim = view_size * view_size  # 961

        # CNN for spatial features (processes local view)
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(n_frames, 32, kernel_size=5, stride=2, padding=2),  # 31->16
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 16->8
            nn.ReLU(),
        )

        # Spatial attention module
        self.spatial_attention = SpatialAttention(64)

        # Calculate CNN output size
        self.cnn_output_size = 64 * 8 * 8  # 4096

        # Position feature encoder
        self.pos_encoder = nn.Sequential(
            nn.Linear(self.pos_dim * n_frames, 128),
            nn.ReLU(),
        )

        # Feature fusion
        fusion_input_size = self.cnn_output_size + 128
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, action_dim),
        )

        # Critic head (value)
        self.critic = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

        # Store last attention for visualization
        self.last_attention = None

    def _parse_state(self, state: torch.Tensor):
        """Parse state into position features and spatial features."""
        batch_size = state.size(0) if state.dim() > 1 else 1
        if state.dim() == 1:
            state = state.unsqueeze(0)

        # Each frame: 16 pos features + 961 spatial features = 977
        frame_size = self.pos_dim + self.spatial_dim

        pos_features = []
        spatial_features = []

        for i in range(self.n_frames):
            start = i * frame_size
            pos_features.append(state[:, start:start + self.pos_dim])
            spatial_features.append(state[:, start + self.pos_dim:start + frame_size])

        # Stack position features: (batch, n_frames * pos_dim)
        pos = torch.cat(pos_features, dim=1)

        # Stack spatial features: (batch, n_frames, H, W)
        spatial = torch.stack(spatial_features, dim=1)
        spatial = spatial.view(batch_size, self.n_frames, self.view_size, self.view_size)

        return pos, spatial

    def forward(self, state: torch.Tensor, return_attention: bool = False):
        """Forward pass with optional attention output."""
        pos, spatial = self._parse_state(state)

        # Encode position features
        pos_encoded = self.pos_encoder(pos)

        # Encode spatial features with CNN
        spatial_encoded = self.spatial_encoder(spatial)

        # Apply spatial attention
        attended, attention_weights = self.spatial_attention(spatial_encoded)
        self.last_attention = attention_weights.detach()

        # Flatten spatial features
        spatial_flat = attended.view(attended.size(0), -1)

        # Fuse features
        fused = torch.cat([spatial_flat, pos_encoded], dim=1)
        features = self.fusion(fused)

        # Output heads
        action_logits = self.actor(features)
        value = self.critic(features)

        if return_attention:
            return action_logits, value, attention_weights
        return action_logits, value

    def get_action(self, state: torch.Tensor, deterministic: bool = False):
        """Get action from policy with attention."""
        action_logits, value, attention = self.forward(state, return_attention=True)
        probs = F.softmax(action_logits, dim=-1)
        dist = torch.distributions.Categorical(probs)

        if deterministic:
            action = probs.argmax(dim=-1)
        else:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action, log_prob, value.squeeze(-1), entropy

    def get_attention_map(self, state: torch.Tensor) -> np.ndarray:
        """Get attention map for visualization (upscaled to view_size)."""
        with torch.no_grad():
            _, _, attention = self.forward(state.unsqueeze(0) if state.dim() == 1 else state,
                                           return_attention=True)
            # attention shape: (batch, 8, 8) - from CNN output
            # Upsample to original view size (31, 31)
            attention_upscaled = F.interpolate(
                attention.unsqueeze(1),  # (batch, 1, 8, 8)
                size=(self.view_size, self.view_size),
                mode='bilinear',
                align_corners=False
            ).squeeze(1)  # (batch, 31, 31)

            return attention_upscaled[0].cpu().numpy()

    def evaluate_actions(self, states: torch.Tensor, actions: torch.Tensor):
        """Evaluate actions for training."""
        action_logits, values = self.forward(states)
        probs = F.softmax(action_logits, dim=-1)
        dist = torch.distributions.Categorical(probs)

        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return log_probs, values.squeeze(-1), entropy

    def get_network_info(self) -> Dict:
        """Get network structure info for visualization."""
        return {
            'type': 'SpatialAttentionActorCritic',
            'layers': [
                {'name': 'input_pos', 'size': self.pos_dim * self.n_frames},
                {'name': 'input_spatial', 'size': f'{self.n_frames}x{self.view_size}x{self.view_size}'},
                {'name': 'cnn_encoder', 'size': '64x8x8'},
                {'name': 'spatial_attention', 'size': '8x8'},
                {'name': 'pos_encoder', 'size': 128},
                {'name': 'fusion', 'size': self.hidden_size},
                {'name': 'actor_output', 'size': self.action_dim},
                {'name': 'critic_output', 'size': 1},
            ],
            'total_params': sum(p.numel() for p in self.parameters()),
            'has_attention': True,
        }


class ActorCritic(nn.Module):
    """
    Actor-Critic neural network (original MLP version).
    - Actor: outputs action probabilities
    - Critic: outputs state value
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_size: int = 128):
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size

        # Shared feature extractor
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, action_dim),
        )

        # Critic head (value)
        self.critic = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, state: torch.Tensor):
        """Forward pass returns action logits and value."""
        features = self.shared(state)
        action_logits = self.actor(features)
        value = self.critic(features)
        return action_logits, value

    def get_action(self, state: torch.Tensor, deterministic: bool = False):
        """
        Get action from policy.
        Returns: action, log_prob, value, entropy
        """
        action_logits, value = self.forward(state)
        probs = F.softmax(action_logits, dim=-1)
        dist = torch.distributions.Categorical(probs)

        if deterministic:
            action = probs.argmax(dim=-1)
        else:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action, log_prob, value.squeeze(-1), entropy

    def evaluate_actions(self, states: torch.Tensor, actions: torch.Tensor):
        """Evaluate actions for training."""
        action_logits, values = self.forward(states)
        probs = F.softmax(action_logits, dim=-1)
        dist = torch.distributions.Categorical(probs)

        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return log_probs, values.squeeze(-1), entropy

    def get_network_info(self) -> Dict:
        """Get network structure info for visualization."""
        return {
            'layers': [
                {'name': 'input', 'size': self.state_dim},
                {'name': 'shared_1', 'size': self.hidden_size},
                {'name': 'shared_2', 'size': self.hidden_size},
                {'name': 'actor_hidden', 'size': self.hidden_size // 2},
                {'name': 'actor_output', 'size': self.action_dim},
                {'name': 'critic_hidden', 'size': self.hidden_size // 2},
                {'name': 'critic_output', 'size': 1},
            ],
            'total_params': sum(p.numel() for p in self.parameters()),
        }


class A2CTrainer:
    """A2C Trainer with real-time data streaming."""

    def __init__(
        self,
        game_config: Optional[GameConfig] = None,
        train_config: Optional[TrainingConfig] = None,
        device: str = 'cpu',
        use_attention: bool = True  # Use attention network by default
    ):
        self.game_config = game_config or GameConfig()
        self.train_config = train_config or TrainingConfig()
        self.device = torch.device(device)
        self.use_attention = use_attention

        # Create environment
        self.env = GameEnv(self.game_config)

        # Create network (attention or original MLP)
        if use_attention:
            self.network = SpatialAttentionActorCritic(
                state_dim=self.env.state_dim,
                action_dim=self.env.action_dim,
                hidden_size=self.train_config.hidden_size,
                view_size=self.env.view_size,
                n_frames=self.env.n_frames
            ).to(self.device)
        else:
            self.network = ActorCritic(
                state_dim=self.env.state_dim,
                action_dim=self.env.action_dim,
                hidden_size=self.train_config.hidden_size
            ).to(self.device)

        # Optimizer
        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=self.train_config.learning_rate
        )

        # Training state
        self.episode = 0
        self.total_steps = 0
        self.training = False
        self.paused = False

        # History for visualization
        self.history: Dict[str, List] = {
            'episode_rewards': [],
            'episode_lengths': [],
            'actor_losses': [],
            'critic_losses': [],
            'entropies': [],
            'apples_per_episode': [],  # Apples eaten per episode
        }

        # Callback for real-time updates
        self.on_step_callback: Optional[Callable] = None
        self.on_episode_callback: Optional[Callable] = None

    def train_step(self) -> Dict:
        """Run one episode and update network."""
        state = self.env.reset()
        state = torch.FloatTensor(state).to(self.device)

        episode_reward = 0
        episode_length = 0

        # Storage for n-step returns
        states = []
        actions = []
        rewards = []
        log_probs = []
        values = []
        dones = []

        # Game states for visualization
        game_frames = []

        while not self.env.done:
            if self.paused:
                time.sleep(0.1)
                continue

            # Get action from policy
            with torch.no_grad():
                action, log_prob, value, _ = self.network.get_action(state.unsqueeze(0))

            action = action.item()
            log_prob = log_prob.item()
            value = value.item()

            # Save evader position before step (for attention visualization)
            # This ensures attention_center matches the state used to compute attention_map
            evader_pos_before_step = self.env.evader_pos.copy()

            # Take step
            next_state, reward, done, info = self.env.step(action)

            # Store transition
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            log_probs.append(log_prob)
            values.append(value)
            dones.append(done)

            # Store game state for visualization
            game_frames.append(self.env.get_game_state())

            episode_reward += reward
            episode_length += 1
            self.total_steps += 1

            # Callback for real-time visualization
            if self.on_step_callback:
                callback_data = {
                    'game_state': self.env.get_game_state(),
                    'action': action,
                    'reward': reward,
                    'value': value,
                    'total_steps': self.total_steps,
                }
                # Add attention map if using attention network
                if self.use_attention and hasattr(self.network, 'get_attention_map'):
                    attention_map = self.network.get_attention_map(state)
                    # Convert to list for JSON serialization, downsample for efficiency
                    # Attention is relative to evader's view (31x31 centered on evader)
                    callback_data['attention_map'] = attention_map.tolist()
                    # Use position before step to match the state used for attention computation
                    callback_data['attention_center'] = evader_pos_before_step
                self.on_step_callback(callback_data)

            state = torch.FloatTensor(next_state).to(self.device)

            # Update every n_steps or at episode end
            if len(states) >= self.train_config.n_steps or done:
                loss_info = self._update(states, actions, rewards, log_probs, values, dones, state)
                states, actions, rewards, log_probs, values, dones = [], [], [], [], [], []

        # Episode finished
        self.episode += 1
        survived = not self.env.caught
        apples_eaten = self.env.apples_eaten

        # Update history
        self.history['episode_rewards'].append(episode_reward)
        self.history['episode_lengths'].append(episode_length)
        self.history['apples_per_episode'].append(apples_eaten)

        episode_info = {
            'episode': self.episode,
            'reward': episode_reward,
            'length': episode_length,
            'survived': survived,
            'apples_eaten': apples_eaten,
            'total_steps': self.total_steps,
            'final_game_state': self.env.get_game_state(),  # Include final state
        }

        if self.on_episode_callback:
            self.on_episode_callback(episode_info)

        return episode_info

    def _update(
        self,
        states: List[torch.Tensor],
        actions: List[int],
        rewards: List[float],
        log_probs: List[float],
        values: List[float],
        dones: List[bool],
        next_state: torch.Tensor
    ) -> Dict:
        """Perform A2C update."""
        # Get bootstrap value
        with torch.no_grad():
            _, _, next_value, _ = self.network.get_action(next_state.unsqueeze(0))
            next_value = next_value.item()

        # Compute returns and advantages
        returns = []
        advantages = []
        R = next_value if not dones[-1] else 0

        for i in reversed(range(len(rewards))):
            R = rewards[i] + self.train_config.gamma * R * (1 - int(dones[i]))
            returns.insert(0, R)
            advantages.insert(0, R - values[i])

        # Convert to tensors
        states_t = torch.stack(states)
        actions_t = torch.LongTensor(actions).to(self.device)
        returns_t = torch.FloatTensor(returns).to(self.device)
        advantages_t = torch.FloatTensor(advantages).to(self.device)

        # Normalize advantages
        if len(advantages_t) > 1:
            advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        # Evaluate actions
        log_probs_new, values_new, entropy = self.network.evaluate_actions(states_t, actions_t)

        # Actor loss (policy gradient)
        actor_loss = -(log_probs_new * advantages_t).mean()

        # Critic loss (value function)
        critic_loss = F.mse_loss(values_new, returns_t)

        # Entropy bonus (encourages exploration)
        entropy_loss = -entropy.mean()

        # Total loss
        loss = (
            actor_loss +
            self.train_config.value_coef * critic_loss +
            self.train_config.entropy_coef * entropy_loss
        )

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), self.train_config.max_grad_norm)
        self.optimizer.step()

        # Store loss info
        self.history['actor_losses'].append(actor_loss.item())
        self.history['critic_losses'].append(critic_loss.item())
        self.history['entropies'].append(-entropy_loss.item())

        return {
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item(),
            'entropy': -entropy_loss.item(),
        }

    def get_action(self, state: np.ndarray, deterministic: bool = False, debug: bool = False) -> int:
        """Get action for inference."""
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action_logits, value = self.network(state_t)
            probs = torch.softmax(action_logits, dim=-1)

            if debug:
                print(f"  Logits: {action_logits.cpu().numpy().flatten()}")
                print(f"  Probs: {probs.cpu().numpy().flatten()}")
                print(f"  Value: {value.item():.3f}")

            if deterministic:
                action = probs.argmax(dim=-1)
            else:
                dist = torch.distributions.Categorical(probs)
                action = dist.sample()

            return action.item()

    def get_action_with_attention(self, state: np.ndarray, deterministic: bool = False) -> Dict:
        """Get action with attention map for visualization."""
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action_logits, value = self.network(state_t)
            probs = torch.softmax(action_logits, dim=-1)

            if deterministic:
                action = probs.argmax(dim=-1)
            else:
                dist = torch.distributions.Categorical(probs)
                action = dist.sample()

            result = {
                'action': action.item(),
                'value': value.item(),
                'probs': probs.cpu().numpy().flatten().tolist(),
            }

            # Add attention map if using attention network
            if self.use_attention and hasattr(self.network, 'get_attention_map'):
                attention_map = self.network.get_attention_map(state_t)
                result['attention_map'] = attention_map.tolist()

            return result

    def save_model(self, path: str):
        """Save model to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'episode': self.episode,
            'total_steps': self.total_steps,
            'history': self.history,
            'game_config': self.game_config,
            'train_config': self.train_config,
            'use_attention': self.use_attention,  # Save network type
        }, path)

    def load_model(self, path: str):
        """Load model from file."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        # Restore game config if available
        if 'game_config' in checkpoint:
            self.game_config = checkpoint['game_config']
            # Recreate environment with loaded config
            self.env = GameEnv(self.game_config)

        # Check if we need to switch network type
        saved_use_attention = checkpoint.get('use_attention', False)
        if saved_use_attention != self.use_attention:
            print(f"Switching network type: use_attention={saved_use_attention}")
            self.use_attention = saved_use_attention
            # Recreate network with correct type
            if self.use_attention:
                self.network = SpatialAttentionActorCritic(
                    state_dim=self.env.state_dim,
                    action_dim=self.env.action_dim,
                    hidden_size=self.train_config.hidden_size,
                    view_size=self.env.view_size,
                    n_frames=self.env.n_frames
                ).to(self.device)
            else:
                self.network = ActorCritic(
                    state_dim=self.env.state_dim,
                    action_dim=self.env.action_dim,
                    hidden_size=self.train_config.hidden_size
                ).to(self.device)
            # Recreate optimizer
            self.optimizer = optim.Adam(
                self.network.parameters(),
                lr=self.train_config.learning_rate
            )

        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # Compatible with both single-env and parallel trainers
        self.episode = checkpoint.get('episode', checkpoint.get('total_episodes', 0))
        self.total_steps = checkpoint.get('total_steps', 0)
        self.history = checkpoint.get('history', {})

        # Set network to eval mode for inference
        self.network.eval()
        print(f"Model loaded: episode={self.episode}, steps={self.total_steps}, attention={self.use_attention}")

    def get_training_stats(self) -> Dict:
        """Get current training statistics."""
        def safe_mean(lst, n=100):
            if not lst:
                return 0.0
            return float(np.mean(lst[-n:]))

        return {
            'episode': int(self.episode),
            'total_steps': int(self.total_steps),
            'avg_reward': safe_mean(self.history.get('episode_rewards', [])),
            'avg_length': safe_mean(self.history.get('episode_lengths', [])),
            'avg_actor_loss': safe_mean(self.history.get('actor_losses', [])),
            'avg_critic_loss': safe_mean(self.history.get('critic_losses', [])),
            'avg_entropy': safe_mean(self.history.get('entropies', [])),
            'avg_apples': safe_mean(self.history.get('apples_per_episode', [])),
        }

    def get_history(self) -> Dict:
        """Get training history for visualization."""
        def to_python_list(lst):
            """Convert numpy types to Python native types."""
            return [float(x) if isinstance(x, (np.integer, np.floating)) else x for x in lst]

        return {
            'episode_rewards': to_python_list(self.history.get('episode_rewards', [])),
            'episode_lengths': to_python_list(self.history.get('episode_lengths', [])),
            'apples_per_episode': to_python_list(self.history.get('apples_per_episode', [])),
            'actor_losses': to_python_list(self.history.get('actor_losses', [])),
            'critic_losses': to_python_list(self.history.get('critic_losses', [])),
            'entropies': to_python_list(self.history.get('entropies', [])),
        }

    def get_network_info(self) -> Dict:
        """Get network info for visualization."""
        return self.network.get_network_info()


if __name__ == "__main__":
    # Quick training test
    trainer = A2CTrainer()

    print("Training for 100 episodes...")
    for i in range(100):
        info = trainer.train_step()
        if (i + 1) % 10 == 0:
            stats = trainer.get_training_stats()
            print(f"Episode {stats['episode']}: "
                  f"Avg Reward = {stats['avg_reward']:.2f}, "
                  f"Survival Rate = {stats['survival_rate']:.2%}")

    # Save model
    trainer.save_model("models/test_model.pt")
    print("Model saved!")
