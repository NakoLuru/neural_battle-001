"""
Parallel A2C Trainer for Chase-Evade Game
Uses vectorized environments for much faster training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Optional, Callable
import time

from game_env import GameEnv, GameConfig
from vec_env import VectorizedGameEnv, SyncVectorizedGameEnv
from a2c_trainer import ActorCritic, TrainingConfig


@dataclass
class ParallelTrainingConfig:
    """Training configuration for parallel A2C"""
    # Environment
    num_envs: int = 64  # Number of parallel environments

    # Learning
    learning_rate: float = 2.5e-4  # Can be higher with more data
    gamma: float = 0.99  # Discount factor
    gae_lambda: float = 0.95  # GAE lambda for advantage estimation
    entropy_coef: float = 0.01  # Entropy coefficient
    value_coef: float = 0.5  # Value loss coefficient
    max_grad_norm: float = 0.5  # Gradient clipping

    # Rollout
    n_steps: int = 128  # Steps per environment before update
    # Total batch size = num_envs * n_steps = 64 * 128 = 8192

    # Network
    hidden_size: int = 256

    # Training
    num_updates: int = 10000  # Number of updates to perform
    log_interval: int = 10  # Log every N updates
    save_interval: int = 100  # Save every N updates

    # Use multiprocessing or sync
    use_multiprocessing: bool = True


class ParallelA2CTrainer:
    """
    Parallel A2C Trainer using vectorized environments.

    Key differences from single-env trainer:
    - Collects data from multiple environments simultaneously
    - Uses GAE (Generalized Advantage Estimation) for better advantage estimates
    - Much higher throughput (samples/second)
    """

    def __init__(
        self,
        game_config: Optional[GameConfig] = None,
        train_config: Optional[ParallelTrainingConfig] = None,
        device: str = 'auto'
    ):
        self.game_config = game_config or GameConfig()
        self.train_config = train_config or ParallelTrainingConfig()

        # Device selection
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Create vectorized environment
        if self.train_config.use_multiprocessing:
            self.vec_env = VectorizedGameEnv(
                num_envs=self.train_config.num_envs,
                game_config=self.game_config
            )
        else:
            self.vec_env = SyncVectorizedGameEnv(
                num_envs=self.train_config.num_envs,
                game_config=self.game_config
            )

        # Create network
        self.network = ActorCritic(
            state_dim=self.vec_env.state_dim,
            action_dim=self.vec_env.action_dim,
            hidden_size=self.train_config.hidden_size
        ).to(self.device)

        # Optimizer
        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=self.train_config.learning_rate,
            eps=1e-5
        )

        # Training state
        self.update_count = 0
        self.total_steps = 0
        self.total_episodes = 0

        # Statistics
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.episode_apples: List[int] = []

        # History for visualization
        self.history: Dict[str, List] = {
            'episode_rewards': [],
            'episode_lengths': [],
            'actor_losses': [],
            'critic_losses': [],
            'entropies': [],
            'apples_per_episode': [],
        }

        # Running episode stats (for each env)
        self.running_rewards = np.zeros(self.train_config.num_envs)
        self.running_lengths = np.zeros(self.train_config.num_envs, dtype=np.int32)
        self.running_apples = np.zeros(self.train_config.num_envs, dtype=np.int32)

        # Initialize states
        self.states = self.vec_env.reset()

    def collect_rollout(self) -> Dict[str, torch.Tensor]:
        """
        Collect a rollout of experience from all environments.

        Returns dict with:
            states: (n_steps, num_envs, state_dim)
            actions: (n_steps, num_envs)
            rewards: (n_steps, num_envs)
            dones: (n_steps, num_envs)
            values: (n_steps, num_envs)
            log_probs: (n_steps, num_envs)
        """
        n_steps = self.train_config.n_steps
        num_envs = self.train_config.num_envs

        # Storage
        states = np.zeros((n_steps, num_envs, self.vec_env.state_dim), dtype=np.float32)
        actions = np.zeros((n_steps, num_envs), dtype=np.int64)
        rewards = np.zeros((n_steps, num_envs), dtype=np.float32)
        dones = np.zeros((n_steps, num_envs), dtype=np.bool_)
        values = np.zeros((n_steps, num_envs), dtype=np.float32)
        log_probs = np.zeros((n_steps, num_envs), dtype=np.float32)

        for step in range(n_steps):
            # Convert states to tensor
            states_t = torch.FloatTensor(self.states).to(self.device)

            # Get actions from policy
            with torch.no_grad():
                action_logits, value = self.network(states_t)
                probs = F.softmax(action_logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample()
                log_prob = dist.log_prob(action)

            # Store
            states[step] = self.states
            actions[step] = action.cpu().numpy()
            values[step] = value.squeeze(-1).cpu().numpy()
            log_probs[step] = log_prob.cpu().numpy()

            # Take step in environments
            self.states, reward, done, infos = self.vec_env.step(action.cpu().numpy())

            rewards[step] = reward
            dones[step] = done

            # Update running stats
            self.running_rewards += reward
            self.running_lengths += 1

            # Track apples from infos
            for i, info in enumerate(infos):
                if info.get('ate_apple', False):
                    self.running_apples[i] += 1

            # Handle episode ends
            for i, (d, info) in enumerate(zip(done, infos)):
                if d:
                    self.total_episodes += 1
                    self.episode_rewards.append(self.running_rewards[i])
                    self.episode_lengths.append(self.running_lengths[i])
                    self.episode_apples.append(self.running_apples[i])

                    # Update history
                    self.history['episode_rewards'].append(self.running_rewards[i])
                    self.history['episode_lengths'].append(self.running_lengths[i])
                    self.history['apples_per_episode'].append(self.running_apples[i])

                    # Reset running stats for this env
                    self.running_rewards[i] = 0
                    self.running_lengths[i] = 0
                    self.running_apples[i] = 0

            self.total_steps += num_envs

        # Get final value for bootstrapping
        with torch.no_grad():
            states_t = torch.FloatTensor(self.states).to(self.device)
            _, final_value = self.network(states_t)
            final_value = final_value.squeeze(-1).cpu().numpy()

        return {
            'states': torch.FloatTensor(states).to(self.device),
            'actions': torch.LongTensor(actions).to(self.device),
            'rewards': rewards,
            'dones': dones,
            'values': values,
            'log_probs': torch.FloatTensor(log_probs).to(self.device),
            'final_value': final_value,
        }

    def compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        final_value: np.ndarray
    ) -> tuple:
        """
        Compute Generalized Advantage Estimation (GAE).

        Args:
            rewards: (n_steps, num_envs)
            values: (n_steps, num_envs)
            dones: (n_steps, num_envs)
            final_value: (num_envs,)

        Returns:
            advantages: (n_steps, num_envs)
            returns: (n_steps, num_envs)
        """
        n_steps = rewards.shape[0]
        gamma = self.train_config.gamma
        gae_lambda = self.train_config.gae_lambda

        advantages = np.zeros_like(rewards)
        last_gae = np.zeros(rewards.shape[1])

        for t in reversed(range(n_steps)):
            if t == n_steps - 1:
                next_value = final_value
            else:
                next_value = values[t + 1]

            next_non_terminal = 1.0 - dones[t].astype(np.float32)
            delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae

        returns = advantages + values
        return advantages, returns

    def update(self, rollout: Dict) -> Dict[str, float]:
        """
        Perform A2C update using collected rollout.

        Returns dict with loss info.
        """
        # Compute advantages and returns
        advantages, returns = self.compute_gae(
            rollout['rewards'],
            rollout['values'],
            rollout['dones'],
            rollout['final_value']
        )

        # Flatten batch
        # (n_steps, num_envs, ...) -> (n_steps * num_envs, ...)
        n_steps = self.train_config.n_steps
        num_envs = self.train_config.num_envs
        batch_size = n_steps * num_envs

        states_flat = rollout['states'].view(batch_size, -1)
        actions_flat = rollout['actions'].view(batch_size)
        advantages_flat = torch.FloatTensor(advantages.flatten()).to(self.device)
        returns_flat = torch.FloatTensor(returns.flatten()).to(self.device)

        # Normalize advantages
        advantages_flat = (advantages_flat - advantages_flat.mean()) / (advantages_flat.std() + 1e-8)

        # Forward pass
        action_logits, values = self.network(states_flat)
        probs = F.softmax(action_logits, dim=-1)
        dist = torch.distributions.Categorical(probs)

        log_probs = dist.log_prob(actions_flat)
        entropy = dist.entropy()

        # Actor loss (policy gradient)
        actor_loss = -(log_probs * advantages_flat).mean()

        # Critic loss (value function)
        critic_loss = F.mse_loss(values.squeeze(-1), returns_flat)

        # Entropy bonus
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

        self.update_count += 1

        # Store losses
        self.history['actor_losses'].append(actor_loss.item())
        self.history['critic_losses'].append(critic_loss.item())
        self.history['entropies'].append(-entropy_loss.item())

        return {
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item(),
            'entropy': -entropy_loss.item(),
            'total_loss': loss.item(),
        }

    def train_step(self) -> Dict:
        """
        Perform one training step (collect rollout + update).

        Returns dict with training info.
        """
        # Collect rollout
        rollout = self.collect_rollout()

        # Update network
        loss_info = self.update(rollout)

        return {
            'update': self.update_count,
            'total_steps': self.total_steps,
            'total_episodes': self.total_episodes,
            **loss_info,
        }

    def get_training_stats(self) -> Dict:
        """Get current training statistics."""
        def safe_mean(lst, n=100):
            if not lst:
                return 0
            return np.mean(lst[-n:])

        return {
            'update': self.update_count,
            'total_steps': self.total_steps,
            'total_episodes': self.total_episodes,
            'avg_reward': safe_mean(self.episode_rewards),
            'avg_length': safe_mean(self.episode_lengths),
            'avg_apples': safe_mean(self.episode_apples),
            'avg_actor_loss': safe_mean(self.history['actor_losses']),
            'avg_critic_loss': safe_mean(self.history['critic_losses']),
            'avg_entropy': safe_mean(self.history['entropies']),
        }

    def get_history(self) -> Dict:
        """Get training history."""
        return self.history.copy()

    def get_action(self, state: np.ndarray, deterministic: bool = False) -> int:
        """Get action for inference (single state)."""
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action_logits, _ = self.network(state_t)
            probs = F.softmax(action_logits, dim=-1)

            if deterministic:
                action = probs.argmax(dim=-1)
            else:
                dist = torch.distributions.Categorical(probs)
                action = dist.sample()

            return action.item()

    def save_model(self, path: str):
        """Save model to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'update_count': self.update_count,
            'total_steps': self.total_steps,
            'total_episodes': self.total_episodes,
            'history': self.history,
            'game_config': self.game_config,
            'train_config': self.train_config,
        }, path)

    def load_model(self, path: str):
        """Load model from file."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        # Restore configs if available
        if 'game_config' in checkpoint:
            self.game_config = checkpoint['game_config']

        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.update_count = checkpoint.get('update_count', 0)
        self.total_steps = checkpoint.get('total_steps', 0)
        self.total_episodes = checkpoint.get('total_episodes', 0)
        self.history = checkpoint.get('history', self.history)

        self.network.eval()
        print(f"Model loaded: updates={self.update_count}, steps={self.total_steps}")

    def close(self):
        """Clean up resources."""
        self.vec_env.close()


if __name__ == "__main__":
    # Quick test
    print("Testing ParallelA2CTrainer...")

    config = ParallelTrainingConfig(
        num_envs=8,
        n_steps=64,
        num_updates=10,
    )

    trainer = ParallelA2CTrainer(train_config=config)

    print(f"State dim: {trainer.vec_env.state_dim}")
    print(f"Action dim: {trainer.vec_env.action_dim}")
    print(f"Device: {trainer.device}")
    print()

    start = time.time()
    for i in range(config.num_updates):
        info = trainer.train_step()
        if (i + 1) % 5 == 0:
            stats = trainer.get_training_stats()
            print(f"Update {info['update']}: "
                  f"Episodes={stats['total_episodes']}, "
                  f"Avg Reward={stats['avg_reward']:.1f}, "
                  f"Entropy={stats['avg_entropy']:.3f}")

    elapsed = time.time() - start
    print()
    print(f"Time: {elapsed:.2f}s")
    print(f"Steps/sec: {trainer.total_steps / elapsed:.0f}")

    trainer.close()
