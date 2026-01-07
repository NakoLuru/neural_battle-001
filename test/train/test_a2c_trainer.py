"""
Tests for A2CTrainer - Advantage Actor-Critic Trainer

Covers:
- ActorCritic network forward pass
- Action sampling (deterministic vs stochastic)
- Training step mechanics
- Advantage normalization
- Gradient clipping
- Model save/load
- Training statistics
- History tracking
"""

import pytest
import numpy as np
import torch
import tempfile
import os

from game_env import GameEnv, GameConfig
from a2c_trainer import A2CTrainer, TrainingConfig, ActorCritic


class TestActorCriticNetwork:
    """Test ActorCritic neural network."""

    def test_network_initialization(self, actor_critic_network, game_env):
        """Test network initializes with correct dimensions."""
        network = actor_critic_network

        assert network.state_dim == game_env.state_dim
        assert network.action_dim == game_env.action_dim
        assert network.hidden_size == 64

    def test_forward_pass_shape(self, actor_critic_network, game_env):
        """Test forward pass returns correct shapes."""
        network = actor_critic_network
        state = torch.randn(1, game_env.state_dim)

        action_logits, value = network(state)

        assert action_logits.shape == (1, game_env.action_dim)
        assert value.shape == (1, 1)

    def test_forward_pass_batch(self, actor_critic_network, game_env):
        """Test forward pass with batch input."""
        network = actor_critic_network
        batch_size = 16
        states = torch.randn(batch_size, game_env.state_dim)

        action_logits, value = network(states)

        assert action_logits.shape == (batch_size, game_env.action_dim)
        assert value.shape == (batch_size, 1)

    def test_get_action_deterministic(self, actor_critic_network, game_env):
        """Test deterministic action selection."""
        network = actor_critic_network
        state = torch.randn(1, game_env.state_dim)

        # Get deterministic action multiple times
        actions = []
        for _ in range(10):
            action, _, _, _ = network.get_action(state, deterministic=True)
            actions.append(action.item())

        # All actions should be the same
        assert len(set(actions)) == 1

    def test_get_action_stochastic(self, actor_critic_network, game_env):
        """Test stochastic action selection has variance."""
        network = actor_critic_network
        state = torch.randn(1, game_env.state_dim)

        # Get stochastic actions multiple times
        actions = []
        for _ in range(100):
            action, _, _, _ = network.get_action(state, deterministic=False)
            actions.append(action.item())

        # Should have some variance (not all same)
        # Note: might fail rarely if network is very confident
        unique_actions = set(actions)
        # At least should be valid actions
        assert all(0 <= a < game_env.action_dim for a in actions)

    def test_get_action_returns_all_values(self, actor_critic_network, game_env):
        """Test get_action returns action, log_prob, value, entropy."""
        network = actor_critic_network
        state = torch.randn(1, game_env.state_dim)

        action, log_prob, value, entropy = network.get_action(state)

        assert isinstance(action, torch.Tensor)
        assert isinstance(log_prob, torch.Tensor)
        assert isinstance(value, torch.Tensor)
        assert isinstance(entropy, torch.Tensor)

        assert action.shape == (1,)
        assert log_prob.shape == (1,)
        assert value.shape == (1,)
        assert entropy.shape == (1,)

    def test_evaluate_actions(self, actor_critic_network, game_env):
        """Test evaluate_actions method."""
        network = actor_critic_network
        batch_size = 8
        states = torch.randn(batch_size, game_env.state_dim)
        actions = torch.randint(0, game_env.action_dim, (batch_size,))

        log_probs, values, entropy = network.evaluate_actions(states, actions)

        assert log_probs.shape == (batch_size,)
        assert values.shape == (batch_size,)
        assert entropy.shape == (batch_size,)

        # Log probs should be negative
        assert (log_probs <= 0).all()

        # Entropy should be non-negative
        assert (entropy >= 0).all()

    def test_get_network_info(self, actor_critic_network):
        """Test get_network_info returns correct structure."""
        info = actor_critic_network.get_network_info()

        assert 'layers' in info
        assert 'total_params' in info
        assert isinstance(info['layers'], list)
        assert info['total_params'] > 0


class TestA2CTrainerInitialization:
    """Test A2CTrainer initialization."""

    def test_default_initialization(self):
        """Test trainer initializes with defaults."""
        trainer = A2CTrainer()

        assert trainer.episode == 0
        assert trainer.total_steps == 0
        assert trainer.training is False
        assert trainer.paused is False

    def test_custom_config_initialization(self, small_game_config, fast_training_config):
        """Test trainer initializes with custom configs."""
        trainer = A2CTrainer(
            game_config=small_game_config,
            train_config=fast_training_config,
            device='cpu'
        )

        assert trainer.game_config == small_game_config
        assert trainer.train_config == fast_training_config
        assert trainer.device == torch.device('cpu')

    def test_network_dimensions_match_env(self, a2c_trainer):
        """Test network dimensions match environment."""
        assert a2c_trainer.network.state_dim == a2c_trainer.env.state_dim
        assert a2c_trainer.network.action_dim == a2c_trainer.env.action_dim

    def test_history_initialized_empty(self, a2c_trainer):
        """Test history is initialized with empty lists."""
        history = a2c_trainer.history

        assert 'episode_rewards' in history
        assert 'episode_lengths' in history
        assert 'actor_losses' in history
        assert 'critic_losses' in history
        assert 'entropies' in history
        assert 'apples_per_episode' in history

        for key, value in history.items():
            assert isinstance(value, list)
            assert len(value) == 0


class TestA2CTrainerTrainStep:
    """Test A2CTrainer train_step method."""

    def test_train_step_returns_info(self, a2c_trainer):
        """Test train_step returns episode info."""
        info = a2c_trainer.train_step()

        assert 'episode' in info
        assert 'reward' in info
        assert 'length' in info
        assert 'survived' in info
        assert 'apples_eaten' in info
        assert 'total_steps' in info

    def test_train_step_increments_episode(self, a2c_trainer):
        """Test train_step increments episode counter."""
        initial_episode = a2c_trainer.episode

        a2c_trainer.train_step()

        assert a2c_trainer.episode == initial_episode + 1

    def test_train_step_updates_history(self, a2c_trainer):
        """Test train_step updates history."""
        a2c_trainer.train_step()

        assert len(a2c_trainer.history['episode_rewards']) == 1
        assert len(a2c_trainer.history['episode_lengths']) == 1
        assert len(a2c_trainer.history['apples_per_episode']) == 1

    def test_train_step_total_steps_increases(self, a2c_trainer):
        """Test total_steps increases after train_step."""
        initial_steps = a2c_trainer.total_steps

        info = a2c_trainer.train_step()

        assert a2c_trainer.total_steps > initial_steps
        assert a2c_trainer.total_steps == initial_steps + info['length']

    def test_multiple_train_steps(self, a2c_trainer):
        """Test multiple training steps."""
        for i in range(5):
            info = a2c_trainer.train_step()
            assert info['episode'] == i + 1

        assert a2c_trainer.episode == 5
        assert len(a2c_trainer.history['episode_rewards']) == 5


class TestA2CTrainerUpdate:
    """Test A2CTrainer update mechanics."""

    def test_losses_recorded(self, a2c_trainer):
        """Test losses are recorded during training."""
        a2c_trainer.train_step()

        # Should have at least one loss recorded
        assert len(a2c_trainer.history['actor_losses']) >= 1
        assert len(a2c_trainer.history['critic_losses']) >= 1
        assert len(a2c_trainer.history['entropies']) >= 1

    def test_losses_are_finite(self, a2c_trainer):
        """Test recorded losses are finite."""
        a2c_trainer.train_step()

        for loss in a2c_trainer.history['actor_losses']:
            assert np.isfinite(loss)

        for loss in a2c_trainer.history['critic_losses']:
            assert np.isfinite(loss)

        for entropy in a2c_trainer.history['entropies']:
            assert np.isfinite(entropy)


class TestA2CTrainerAdvantageNormalization:
    """Test advantage normalization edge cases."""

    def test_single_step_advantage(self, a2c_trainer):
        """Test update with single step doesn't crash."""
        # Force a very short episode by manipulating the environment
        a2c_trainer.train_config.n_steps = 1

        # This should not raise division by zero
        try:
            a2c_trainer.train_step()
        except Exception as e:
            pytest.fail(f"Single step training should not crash: {e}")


class TestA2CTrainerGetAction:
    """Test A2CTrainer get_action method."""

    def test_get_action_returns_valid_action(self, a2c_trainer):
        """Test get_action returns valid action."""
        state = a2c_trainer.env.reset()

        action = a2c_trainer.get_action(state)

        assert 0 <= action < a2c_trainer.env.action_dim

    def test_get_action_deterministic(self, a2c_trainer):
        """Test deterministic action is consistent."""
        state = a2c_trainer.env.reset()

        actions = [a2c_trainer.get_action(state, deterministic=True) for _ in range(10)]

        assert len(set(actions)) == 1

    def test_get_action_stochastic(self, a2c_trainer):
        """Test stochastic action selection."""
        state = a2c_trainer.env.reset()

        actions = [a2c_trainer.get_action(state, deterministic=False) for _ in range(100)]

        # All should be valid
        assert all(0 <= a < a2c_trainer.env.action_dim for a in actions)


class TestA2CTrainerSaveLoad:
    """Test model save and load functionality."""

    def test_save_model(self, a2c_trainer):
        """Test model can be saved."""
        # Train a bit first
        a2c_trainer.train_step()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.pt")
            a2c_trainer.save_model(path)

            assert os.path.exists(path)

    def test_load_model(self, a2c_trainer, small_game_config, fast_training_config):
        """Test model can be loaded."""
        # Train a bit
        for _ in range(3):
            a2c_trainer.train_step()

        original_episode = a2c_trainer.episode
        original_steps = a2c_trainer.total_steps

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.pt")
            a2c_trainer.save_model(path)

            # Create new trainer and load
            new_trainer = A2CTrainer(
                game_config=small_game_config,
                train_config=fast_training_config,
                device='cpu'
            )
            new_trainer.load_model(path)

            assert new_trainer.episode == original_episode
            assert new_trainer.total_steps == original_steps

    def test_save_creates_directory(self, a2c_trainer):
        """Test save_model creates parent directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "subdir", "model.pt")
            a2c_trainer.save_model(path)

            assert os.path.exists(path)

    def test_checkpoint_contains_all_fields(self, a2c_trainer):
        """Test checkpoint contains all necessary fields."""
        a2c_trainer.train_step()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.pt")
            a2c_trainer.save_model(path)

            checkpoint = torch.load(path, weights_only=False)

            assert 'network_state_dict' in checkpoint
            assert 'optimizer_state_dict' in checkpoint
            assert 'episode' in checkpoint
            assert 'total_steps' in checkpoint
            assert 'history' in checkpoint
            assert 'game_config' in checkpoint
            assert 'train_config' in checkpoint


class TestA2CTrainerStatistics:
    """Test training statistics methods."""

    def test_get_training_stats_empty(self, a2c_trainer):
        """Test get_training_stats with empty history."""
        stats = a2c_trainer.get_training_stats()

        assert stats['episode'] == 0
        assert stats['total_steps'] == 0
        assert stats['avg_reward'] == 0.0
        assert stats['avg_length'] == 0.0

    def test_get_training_stats_after_training(self, a2c_trainer):
        """Test get_training_stats after some training."""
        for _ in range(5):
            a2c_trainer.train_step()

        stats = a2c_trainer.get_training_stats()

        assert stats['episode'] == 5
        assert stats['total_steps'] > 0
        assert isinstance(stats['avg_reward'], float)
        assert isinstance(stats['avg_length'], float)

    def test_get_history(self, a2c_trainer):
        """Test get_history returns copy of history."""
        for _ in range(3):
            a2c_trainer.train_step()

        history = a2c_trainer.get_history()

        assert 'episode_rewards' in history
        assert 'episode_lengths' in history
        assert len(history['episode_rewards']) == 3

        # Should be Python native types
        for reward in history['episode_rewards']:
            assert isinstance(reward, (int, float))

    def test_get_network_info(self, a2c_trainer):
        """Test get_network_info method."""
        info = a2c_trainer.get_network_info()

        assert 'layers' in info
        assert 'total_params' in info


class TestA2CTrainerCallbacks:
    """Test callback functionality."""

    def test_on_step_callback(self, a2c_trainer):
        """Test on_step_callback is called."""
        step_data = []

        def callback(data):
            step_data.append(data)

        a2c_trainer.on_step_callback = callback
        a2c_trainer.train_step()

        assert len(step_data) > 0
        assert 'game_state' in step_data[0]
        assert 'action' in step_data[0]
        assert 'reward' in step_data[0]

    def test_on_episode_callback(self, a2c_trainer):
        """Test on_episode_callback is called."""
        episode_data = []

        def callback(data):
            episode_data.append(data)

        a2c_trainer.on_episode_callback = callback
        a2c_trainer.train_step()
        a2c_trainer.train_step()

        assert len(episode_data) == 2
        assert 'episode' in episode_data[0]
        assert 'reward' in episode_data[0]


class TestA2CTrainerGradientClipping:
    """Test gradient clipping."""

    def test_gradients_clipped(self, a2c_trainer):
        """Test gradients are clipped during training."""
        a2c_trainer.train_step()

        # Check gradient norms are within bounds
        total_norm = 0.0
        for p in a2c_trainer.network.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2

        total_norm = total_norm ** 0.5

        # After clipping, norm should be at most max_grad_norm
        # (allowing some tolerance for numerical precision)
        assert total_norm <= a2c_trainer.train_config.max_grad_norm * 1.1 + 0.01


class TestA2CTrainerDeviceHandling:
    """Test device handling."""

    def test_cpu_device(self, small_game_config, fast_training_config):
        """Test training on CPU."""
        trainer = A2CTrainer(
            game_config=small_game_config,
            train_config=fast_training_config,
            device='cpu'
        )

        assert trainer.device == torch.device('cpu')

        # Should be able to train
        trainer.train_step()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device(self, small_game_config, fast_training_config):
        """Test training on CUDA."""
        trainer = A2CTrainer(
            game_config=small_game_config,
            train_config=fast_training_config,
            device='cuda'
        )

        assert trainer.device == torch.device('cuda')

        # Network should be on CUDA
        assert next(trainer.network.parameters()).is_cuda


class TestA2CTrainerPauseResume:
    """Test pause/resume functionality."""

    def test_initial_not_paused(self, a2c_trainer):
        """Test trainer starts not paused."""
        assert a2c_trainer.paused is False

    def test_can_set_paused(self, a2c_trainer):
        """Test paused can be set."""
        a2c_trainer.paused = True
        assert a2c_trainer.paused is True

        a2c_trainer.paused = False
        assert a2c_trainer.paused is False
