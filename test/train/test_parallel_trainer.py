"""
Tests for ParallelA2CTrainer - Parallel Advantage Actor-Critic Trainer

Covers:
- Parallel training initialization
- GAE (Generalized Advantage Estimation) computation
- Rollout collection
- Batch processing
- Episode tracking across multiple environments
- Training statistics
- Model save/load with parallel trainer
- Device selection (auto/cpu/cuda)
"""

import pytest
import numpy as np
import torch
import tempfile
import os

from game_env import GameConfig
from a2c_parallel import ParallelA2CTrainer, ParallelTrainingConfig


class TestParallelTrainerInitialization:
    """Test ParallelA2CTrainer initialization."""

    def test_initialization_with_defaults(self, small_game_config):
        """Test trainer initializes with default config."""
        config = ParallelTrainingConfig(
            num_envs=2,
            n_steps=8,
            use_multiprocessing=False,
        )
        trainer = ParallelA2CTrainer(
            game_config=small_game_config,
            train_config=config,
            device='cpu'
        )

        try:
            assert trainer.update_count == 0
            assert trainer.total_steps == 0
            assert trainer.total_episodes == 0
        finally:
            trainer.close()

    def test_custom_config(self, small_game_config):
        """Test trainer with custom config."""
        config = ParallelTrainingConfig(
            num_envs=4,
            learning_rate=1e-4,
            gamma=0.95,
            gae_lambda=0.9,
            n_steps=32,
            hidden_size=128,
            use_multiprocessing=False,
        )
        trainer = ParallelA2CTrainer(
            game_config=small_game_config,
            train_config=config,
            device='cpu'
        )

        try:
            assert trainer.train_config.num_envs == 4
            assert trainer.train_config.learning_rate == 1e-4
            assert trainer.train_config.gamma == 0.95
        finally:
            trainer.close()

    def test_network_dimensions(self, parallel_trainer):
        """Test network dimensions match environment."""
        assert parallel_trainer.network.state_dim == parallel_trainer.vec_env.state_dim
        assert parallel_trainer.network.action_dim == parallel_trainer.vec_env.action_dim

    def test_initial_states_shape(self, parallel_trainer):
        """Test initial states have correct shape."""
        num_envs = parallel_trainer.train_config.num_envs
        state_dim = parallel_trainer.vec_env.state_dim

        assert parallel_trainer.states.shape == (num_envs, state_dim)

    def test_running_stats_initialized(self, parallel_trainer):
        """Test running statistics are initialized."""
        num_envs = parallel_trainer.train_config.num_envs

        assert parallel_trainer.running_rewards.shape == (num_envs,)
        assert parallel_trainer.running_lengths.shape == (num_envs,)
        assert parallel_trainer.running_apples.shape == (num_envs,)

        np.testing.assert_array_equal(parallel_trainer.running_rewards, np.zeros(num_envs))


class TestParallelTrainerCollectRollout:
    """Test rollout collection."""

    def test_rollout_shapes(self, parallel_trainer):
        """Test collected rollout has correct shapes."""
        rollout = parallel_trainer.collect_rollout()

        n_steps = parallel_trainer.train_config.n_steps
        num_envs = parallel_trainer.train_config.num_envs
        state_dim = parallel_trainer.vec_env.state_dim

        assert rollout['states'].shape == (n_steps, num_envs, state_dim)
        assert rollout['actions'].shape == (n_steps, num_envs)
        assert rollout['rewards'].shape == (n_steps, num_envs)
        assert rollout['dones'].shape == (n_steps, num_envs)
        assert rollout['values'].shape == (n_steps, num_envs)
        assert rollout['log_probs'].shape == (n_steps, num_envs)
        assert rollout['final_value'].shape == (num_envs,)

    def test_rollout_actions_valid(self, parallel_trainer):
        """Test collected actions are valid."""
        rollout = parallel_trainer.collect_rollout()

        actions = rollout['actions'].cpu().numpy()
        action_dim = parallel_trainer.vec_env.action_dim

        assert (actions >= 0).all()
        assert (actions < action_dim).all()

    def test_rollout_increases_total_steps(self, parallel_trainer):
        """Test rollout increases total steps."""
        initial_steps = parallel_trainer.total_steps

        parallel_trainer.collect_rollout()

        expected_new_steps = parallel_trainer.train_config.n_steps * parallel_trainer.train_config.num_envs
        assert parallel_trainer.total_steps == initial_steps + expected_new_steps


class TestParallelTrainerGAE:
    """Test GAE (Generalized Advantage Estimation) computation."""

    def test_gae_output_shapes(self, parallel_trainer):
        """Test GAE returns correct shapes."""
        n_steps = 16
        num_envs = 4

        rewards = np.random.randn(n_steps, num_envs).astype(np.float32)
        values = np.random.randn(n_steps, num_envs).astype(np.float32)
        dones = np.random.randint(0, 2, (n_steps, num_envs)).astype(np.bool_)
        final_value = np.random.randn(num_envs).astype(np.float32)

        advantages, returns = parallel_trainer.compute_gae(rewards, values, dones, final_value)

        assert advantages.shape == (n_steps, num_envs)
        assert returns.shape == (n_steps, num_envs)

    def test_gae_returns_equal_advantages_plus_values(self, parallel_trainer):
        """Test returns = advantages + values."""
        n_steps = 8
        num_envs = 2

        rewards = np.random.randn(n_steps, num_envs).astype(np.float32)
        values = np.random.randn(n_steps, num_envs).astype(np.float32)
        dones = np.zeros((n_steps, num_envs), dtype=np.bool_)
        final_value = np.random.randn(num_envs).astype(np.float32)

        advantages, returns = parallel_trainer.compute_gae(rewards, values, dones, final_value)

        np.testing.assert_allclose(returns, advantages + values, rtol=1e-5)

    def test_gae_with_terminal_states(self, parallel_trainer):
        """Test GAE handles terminal states correctly."""
        n_steps = 8
        num_envs = 2

        rewards = np.ones((n_steps, num_envs), dtype=np.float32)
        values = np.ones((n_steps, num_envs), dtype=np.float32)
        dones = np.zeros((n_steps, num_envs), dtype=np.bool_)
        dones[4, 0] = True  # Episode ends at step 4 for env 0
        final_value = np.ones(num_envs, dtype=np.float32)

        advantages, returns = parallel_trainer.compute_gae(rewards, values, dones, final_value)

        # Advantages should be finite
        assert np.isfinite(advantages).all()
        assert np.isfinite(returns).all()

    def test_gae_zero_rewards(self, parallel_trainer):
        """Test GAE with zero rewards."""
        n_steps = 8
        num_envs = 2

        rewards = np.zeros((n_steps, num_envs), dtype=np.float32)
        values = np.zeros((n_steps, num_envs), dtype=np.float32)
        dones = np.zeros((n_steps, num_envs), dtype=np.bool_)
        final_value = np.zeros(num_envs, dtype=np.float32)

        advantages, returns = parallel_trainer.compute_gae(rewards, values, dones, final_value)

        # With zero everything, advantages and returns should be zero
        np.testing.assert_array_almost_equal(advantages, np.zeros_like(advantages))
        np.testing.assert_array_almost_equal(returns, np.zeros_like(returns))


class TestParallelTrainerUpdate:
    """Test parallel trainer update mechanics."""

    def test_update_returns_loss_info(self, parallel_trainer):
        """Test update returns loss information."""
        rollout = parallel_trainer.collect_rollout()
        loss_info = parallel_trainer.update(rollout)

        assert 'actor_loss' in loss_info
        assert 'critic_loss' in loss_info
        assert 'entropy' in loss_info
        assert 'total_loss' in loss_info

    def test_update_increments_count(self, parallel_trainer):
        """Test update increments update count."""
        initial_count = parallel_trainer.update_count

        rollout = parallel_trainer.collect_rollout()
        parallel_trainer.update(rollout)

        assert parallel_trainer.update_count == initial_count + 1

    def test_update_records_losses(self, parallel_trainer):
        """Test update records losses in history."""
        rollout = parallel_trainer.collect_rollout()
        parallel_trainer.update(rollout)

        assert len(parallel_trainer.history['actor_losses']) >= 1
        assert len(parallel_trainer.history['critic_losses']) >= 1
        assert len(parallel_trainer.history['entropies']) >= 1

    def test_losses_are_finite(self, parallel_trainer):
        """Test recorded losses are finite."""
        rollout = parallel_trainer.collect_rollout()
        loss_info = parallel_trainer.update(rollout)

        assert np.isfinite(loss_info['actor_loss'])
        assert np.isfinite(loss_info['critic_loss'])
        assert np.isfinite(loss_info['entropy'])
        assert np.isfinite(loss_info['total_loss'])


class TestParallelTrainerTrainStep:
    """Test parallel trainer train_step method."""

    def test_train_step_returns_info(self, parallel_trainer):
        """Test train_step returns training info."""
        info = parallel_trainer.train_step()

        assert 'update' in info
        assert 'total_steps' in info
        assert 'total_episodes' in info
        assert 'actor_loss' in info
        assert 'critic_loss' in info

    def test_train_step_updates_counters(self, parallel_trainer):
        """Test train_step updates counters."""
        initial_update = parallel_trainer.update_count
        initial_steps = parallel_trainer.total_steps

        parallel_trainer.train_step()

        assert parallel_trainer.update_count == initial_update + 1
        assert parallel_trainer.total_steps > initial_steps

    def test_multiple_train_steps(self, parallel_trainer):
        """Test multiple training steps."""
        for i in range(3):
            info = parallel_trainer.train_step()
            assert info['update'] == i + 1

        assert parallel_trainer.update_count == 3


class TestParallelTrainerEpisodeTracking:
    """Test episode tracking across multiple environments."""

    def test_episode_count_increases(self, parallel_trainer):
        """Test episode count increases over training."""
        initial_episodes = parallel_trainer.total_episodes

        # Run multiple train steps to complete some episodes
        for _ in range(10):
            parallel_trainer.train_step()

        # Should have completed at least one episode
        assert parallel_trainer.total_episodes > initial_episodes

    def test_episode_rewards_recorded(self, parallel_trainer):
        """Test episode rewards are recorded."""
        # Run until at least one episode completes
        for _ in range(20):
            parallel_trainer.train_step()
            if parallel_trainer.total_episodes > 0:
                break

        if parallel_trainer.total_episodes > 0:
            assert len(parallel_trainer.episode_rewards) > 0
            assert len(parallel_trainer.history['episode_rewards']) > 0

    def test_episode_lengths_recorded(self, parallel_trainer):
        """Test episode lengths are recorded."""
        for _ in range(20):
            parallel_trainer.train_step()
            if parallel_trainer.total_episodes > 0:
                break

        if parallel_trainer.total_episodes > 0:
            assert len(parallel_trainer.episode_lengths) > 0

    def test_running_stats_reset_on_episode_end(self, parallel_trainer):
        """Test running stats are reset when episode ends."""
        # This is tested implicitly by episode recording
        for _ in range(20):
            parallel_trainer.train_step()

        # Running stats should be within reasonable bounds
        # (not accumulated over entire training)
        max_episode_length = 1000  # Reasonable upper bound
        assert (parallel_trainer.running_lengths < max_episode_length).all()


class TestParallelTrainerStatistics:
    """Test training statistics methods."""

    def test_get_training_stats_structure(self, parallel_trainer):
        """Test get_training_stats returns correct structure."""
        stats = parallel_trainer.get_training_stats()

        assert 'update' in stats
        assert 'total_steps' in stats
        assert 'total_episodes' in stats
        assert 'avg_reward' in stats
        assert 'avg_length' in stats
        assert 'avg_apples' in stats
        assert 'avg_actor_loss' in stats
        assert 'avg_critic_loss' in stats
        assert 'avg_entropy' in stats

    def test_get_training_stats_empty(self, parallel_trainer):
        """Test get_training_stats with no training."""
        stats = parallel_trainer.get_training_stats()

        assert stats['update'] == 0
        assert stats['total_steps'] == 0
        assert stats['avg_reward'] == 0

    def test_get_training_stats_after_training(self, parallel_trainer):
        """Test get_training_stats after training."""
        for _ in range(5):
            parallel_trainer.train_step()

        stats = parallel_trainer.get_training_stats()

        assert stats['update'] == 5
        assert stats['total_steps'] > 0

    def test_get_history(self, parallel_trainer):
        """Test get_history returns copy."""
        parallel_trainer.train_step()

        history = parallel_trainer.get_history()

        # Should be a copy
        history['actor_losses'].append(999)
        assert 999 not in parallel_trainer.history['actor_losses']


class TestParallelTrainerGetAction:
    """Test get_action method for inference."""

    def test_get_action_single_state(self, parallel_trainer):
        """Test get_action with single state."""
        state = parallel_trainer.states[0]
        action = parallel_trainer.get_action(state)

        assert 0 <= action < parallel_trainer.vec_env.action_dim

    def test_get_action_deterministic(self, parallel_trainer):
        """Test deterministic action selection."""
        state = parallel_trainer.states[0]

        actions = [parallel_trainer.get_action(state, deterministic=True) for _ in range(10)]

        # All should be same
        assert len(set(actions)) == 1

    def test_get_action_stochastic(self, parallel_trainer):
        """Test stochastic action selection."""
        state = parallel_trainer.states[0]

        actions = [parallel_trainer.get_action(state, deterministic=False) for _ in range(50)]

        # All should be valid
        assert all(0 <= a < parallel_trainer.vec_env.action_dim for a in actions)


class TestParallelTrainerSaveLoad:
    """Test model save and load functionality."""

    def test_save_model(self, parallel_trainer):
        """Test model can be saved."""
        parallel_trainer.train_step()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.pt")
            parallel_trainer.save_model(path)

            assert os.path.exists(path)

    def test_load_model(self, small_game_config, fast_parallel_config):
        """Test model can be loaded."""
        trainer1 = ParallelA2CTrainer(
            game_config=small_game_config,
            train_config=fast_parallel_config,
            device='cpu'
        )

        try:
            for _ in range(3):
                trainer1.train_step()

            original_updates = trainer1.update_count
            original_steps = trainer1.total_steps

            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "model.pt")
                trainer1.save_model(path)

                # Create new trainer and load
                trainer2 = ParallelA2CTrainer(
                    game_config=small_game_config,
                    train_config=fast_parallel_config,
                    device='cpu'
                )
                try:
                    trainer2.load_model(path)

                    assert trainer2.update_count == original_updates
                    assert trainer2.total_steps == original_steps
                finally:
                    trainer2.close()
        finally:
            trainer1.close()

    def test_checkpoint_contents(self, parallel_trainer):
        """Test checkpoint contains required fields."""
        parallel_trainer.train_step()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.pt")
            parallel_trainer.save_model(path)

            checkpoint = torch.load(path, weights_only=False)

            assert 'network_state_dict' in checkpoint
            assert 'optimizer_state_dict' in checkpoint
            assert 'update_count' in checkpoint
            assert 'total_steps' in checkpoint
            assert 'total_episodes' in checkpoint
            assert 'history' in checkpoint
            assert 'game_config' in checkpoint
            assert 'train_config' in checkpoint


class TestParallelTrainerDeviceHandling:
    """Test device selection and handling."""

    def test_cpu_device(self, small_game_config, fast_parallel_config):
        """Test explicit CPU device."""
        trainer = ParallelA2CTrainer(
            game_config=small_game_config,
            train_config=fast_parallel_config,
            device='cpu'
        )

        try:
            assert trainer.device == torch.device('cpu')
            trainer.train_step()  # Should work
        finally:
            trainer.close()

    def test_auto_device_selection(self, small_game_config, fast_parallel_config):
        """Test auto device selection."""
        trainer = ParallelA2CTrainer(
            game_config=small_game_config,
            train_config=fast_parallel_config,
            device='auto'
        )

        try:
            expected_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            assert trainer.device == expected_device
        finally:
            trainer.close()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device(self, small_game_config, fast_parallel_config):
        """Test CUDA device."""
        trainer = ParallelA2CTrainer(
            game_config=small_game_config,
            train_config=fast_parallel_config,
            device='cuda'
        )

        try:
            assert trainer.device == torch.device('cuda')
            assert next(trainer.network.parameters()).is_cuda
        finally:
            trainer.close()


class TestParallelTrainerMultiprocessingMode:
    """Test multiprocessing vs sync mode."""

    def test_sync_mode(self, small_game_config):
        """Test synchronous mode works."""
        config = ParallelTrainingConfig(
            num_envs=2,
            n_steps=8,
            use_multiprocessing=False,
        )
        trainer = ParallelA2CTrainer(
            game_config=small_game_config,
            train_config=config,
            device='cpu'
        )

        try:
            trainer.train_step()
            assert trainer.update_count == 1
        finally:
            trainer.close()

    def test_multiprocessing_mode(self, small_game_config):
        """Test multiprocessing mode works."""
        config = ParallelTrainingConfig(
            num_envs=2,
            n_steps=8,
            use_multiprocessing=True,
        )
        trainer = ParallelA2CTrainer(
            game_config=small_game_config,
            train_config=config,
            device='cpu'
        )

        try:
            trainer.train_step()
            assert trainer.update_count == 1
        finally:
            trainer.close()


class TestParallelTrainerResourceCleanup:
    """Test resource cleanup."""

    def test_close_method(self, small_game_config, fast_parallel_config):
        """Test close method cleans up resources."""
        trainer = ParallelA2CTrainer(
            game_config=small_game_config,
            train_config=fast_parallel_config,
            device='cpu'
        )

        trainer.train_step()
        trainer.close()

        # Should be able to call close multiple times without error
        trainer.close()

    def test_context_manager_cleanup(self, small_game_config, fast_parallel_config):
        """Test cleanup when using as context (via fixture)."""
        # The parallel_trainer fixture already handles cleanup
        # This test verifies the pattern works
        trainer = ParallelA2CTrainer(
            game_config=small_game_config,
            train_config=fast_parallel_config,
            device='cpu'
        )

        try:
            trainer.train_step()
        finally:
            trainer.close()
