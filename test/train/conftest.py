"""
Shared fixtures for training tests
"""

import sys
from pathlib import Path

# Add backend to path for imports
backend_path = Path(__file__).parent.parent.parent / "backend"
sys.path.insert(0, str(backend_path))

import pytest
import numpy as np
import torch

from game_env import GameEnv, GameConfig
from a2c_trainer import A2CTrainer, TrainingConfig, ActorCritic
from a2c_parallel import ParallelA2CTrainer, ParallelTrainingConfig
from vec_env import VectorizedGameEnv, SyncVectorizedGameEnv


@pytest.fixture
def small_game_config():
    """Small game config for faster tests."""
    return GameConfig(
        grid_size=15,
        num_obstacles=10,
        max_steps=100,
        chaser_speed=0.8,
        apple_reward=100.0,
        caught_penalty=-100.0,
        step_penalty=-0.1,
        wall_penalty=-5.0,
    )


@pytest.fixture
def default_game_config():
    """Default game config."""
    return GameConfig()


@pytest.fixture
def game_env(small_game_config):
    """Game environment with small config."""
    return GameEnv(small_game_config)


@pytest.fixture
def default_game_env():
    """Game environment with default config."""
    return GameEnv()


@pytest.fixture
def fast_training_config():
    """Fast training config for tests."""
    return TrainingConfig(
        learning_rate=1e-3,
        gamma=0.99,
        entropy_coef=0.01,
        value_coef=0.5,
        max_grad_norm=0.5,
        n_steps=8,
        hidden_size=64,
    )


@pytest.fixture
def a2c_trainer(small_game_config, fast_training_config):
    """A2C trainer with small configs."""
    return A2CTrainer(
        game_config=small_game_config,
        train_config=fast_training_config,
        device='cpu'
    )


@pytest.fixture
def fast_parallel_config():
    """Fast parallel training config for tests."""
    return ParallelTrainingConfig(
        num_envs=4,
        learning_rate=1e-3,
        gamma=0.99,
        gae_lambda=0.95,
        entropy_coef=0.01,
        value_coef=0.5,
        max_grad_norm=0.5,
        n_steps=16,
        hidden_size=64,
        use_multiprocessing=False,  # Use sync for faster tests
    )


@pytest.fixture
def parallel_trainer(small_game_config, fast_parallel_config):
    """Parallel A2C trainer with small configs."""
    trainer = ParallelA2CTrainer(
        game_config=small_game_config,
        train_config=fast_parallel_config,
        device='cpu'
    )
    yield trainer
    trainer.close()


@pytest.fixture
def sync_vec_env(small_game_config):
    """Synchronous vectorized environment."""
    env = SyncVectorizedGameEnv(num_envs=4, game_config=small_game_config)
    yield env
    env.close()


@pytest.fixture
def actor_critic_network(game_env):
    """Actor-Critic network."""
    return ActorCritic(
        state_dim=game_env.state_dim,
        action_dim=game_env.action_dim,
        hidden_size=64
    )


@pytest.fixture
def random_seed():
    """Set random seed for reproducibility."""
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)
    return seed
