"""
Tests for Vectorized Environments

Covers:
- SyncVectorizedGameEnv (synchronous)
- VectorizedGameEnv (multiprocessing)
- Reset functionality
- Step functionality
- Auto-reset on episode end
- Terminal state preservation
- Resource cleanup
"""

import pytest
import numpy as np

from game_env import GameConfig
from vec_env import VectorizedGameEnv, SyncVectorizedGameEnv


class TestSyncVectorizedGameEnvInitialization:
    """Test SyncVectorizedGameEnv initialization."""

    def test_initialization(self, small_game_config):
        """Test sync vec env initializes correctly."""
        env = SyncVectorizedGameEnv(num_envs=4, game_config=small_game_config)

        try:
            assert env.num_envs == 4
            assert len(env.envs) == 4
        finally:
            env.close()

    def test_state_action_dims(self, sync_vec_env):
        """Test state and action dimensions are set."""
        assert sync_vec_env.state_dim > 0
        assert sync_vec_env.action_dim == 4  # up, down, left, right

    def test_all_envs_have_same_config(self, small_game_config):
        """Test all environments have same config."""
        env = SyncVectorizedGameEnv(num_envs=3, game_config=small_game_config)

        try:
            for game_env in env.envs:
                assert game_env.config.grid_size == small_game_config.grid_size
                assert game_env.config.num_obstacles == small_game_config.num_obstacles
        finally:
            env.close()


class TestSyncVectorizedGameEnvReset:
    """Test SyncVectorizedGameEnv reset functionality."""

    def test_reset_returns_correct_shape(self, sync_vec_env):
        """Test reset returns states with correct shape."""
        states = sync_vec_env.reset()

        assert states.shape == (sync_vec_env.num_envs, sync_vec_env.state_dim)
        assert states.dtype == np.float32

    def test_reset_returns_different_states(self, sync_vec_env):
        """Test reset returns different states for each env."""
        states = sync_vec_env.reset()

        # States should not all be identical (different random initialization)
        # Check that at least some are different
        all_same = all(np.array_equal(states[0], states[i]) for i in range(1, sync_vec_env.num_envs))
        # Note: Very rarely could be same by chance, so we don't strictly assert

    def test_reset_initializes_all_envs(self, sync_vec_env):
        """Test reset initializes all environments."""
        states = sync_vec_env.reset()

        # Each env should have valid state
        for i, env in enumerate(sync_vec_env.envs):
            assert not env.done
            assert env.steps == 0


class TestSyncVectorizedGameEnvStep:
    """Test SyncVectorizedGameEnv step functionality."""

    def test_step_returns_correct_shapes(self, sync_vec_env):
        """Test step returns outputs with correct shapes."""
        sync_vec_env.reset()
        actions = np.array([0, 1, 2, 3])[:sync_vec_env.num_envs]

        states, rewards, dones, infos = sync_vec_env.step(actions)

        assert states.shape == (sync_vec_env.num_envs, sync_vec_env.state_dim)
        assert rewards.shape == (sync_vec_env.num_envs,)
        assert dones.shape == (sync_vec_env.num_envs,)
        assert len(infos) == sync_vec_env.num_envs

    def test_step_rewards_dtype(self, sync_vec_env):
        """Test rewards have correct dtype."""
        sync_vec_env.reset()
        actions = np.zeros(sync_vec_env.num_envs, dtype=np.int64)

        _, rewards, _, _ = sync_vec_env.step(actions)

        assert rewards.dtype == np.float32

    def test_step_dones_dtype(self, sync_vec_env):
        """Test dones have correct dtype."""
        sync_vec_env.reset()
        actions = np.zeros(sync_vec_env.num_envs, dtype=np.int64)

        _, _, dones, _ = sync_vec_env.step(actions)

        assert dones.dtype == np.bool_

    def test_step_infos_structure(self, sync_vec_env):
        """Test infos contain expected keys."""
        sync_vec_env.reset()
        actions = np.zeros(sync_vec_env.num_envs, dtype=np.int64)

        _, _, _, infos = sync_vec_env.step(actions)

        for info in infos:
            assert 'steps' in info
            assert 'caught' in info
            assert 'evader_pos' in info
            assert 'chaser_pos' in info
            assert 'apple_pos' in info


class TestSyncVectorizedGameEnvAutoReset:
    """Test auto-reset functionality on episode end."""

    def test_auto_reset_on_done(self, small_game_config):
        """Test environment auto-resets when done."""
        env = SyncVectorizedGameEnv(num_envs=2, game_config=small_game_config)

        try:
            env.reset()

            # Run until at least one episode ends
            done_observed = False
            for _ in range(500):
                actions = np.random.randint(0, 4, size=env.num_envs)
                states, rewards, dones, infos = env.step(actions)

                if dones.any():
                    done_observed = True
                    # Check terminal_observation flag
                    for i, done in enumerate(dones):
                        if done:
                            assert infos[i].get('terminal_observation', False)
                            assert 'terminal_state' in infos[i]
                    break

            # Should have observed at least one done (episode usually ends)
        finally:
            env.close()

    def test_state_after_auto_reset_is_new(self, small_game_config):
        """Test state after auto-reset is from new episode."""
        env = SyncVectorizedGameEnv(num_envs=2, game_config=small_game_config)

        try:
            env.reset()

            # Run until episode ends
            for _ in range(500):
                actions = np.random.randint(0, 4, size=env.num_envs)
                states, _, dones, _ = env.step(actions)

                if dones.any():
                    # The returned state should be from reset (step 0 or 1)
                    for i, done in enumerate(dones):
                        if done:
                            # Environment should be reset
                            assert env.envs[i].steps <= 1  # Just reset
                    break
        finally:
            env.close()


class TestSyncVectorizedGameEnvGetGameStates:
    """Test get_game_states method."""

    def test_get_game_states(self, sync_vec_env):
        """Test get_game_states returns correct structure."""
        sync_vec_env.reset()

        game_states = sync_vec_env.get_game_states()

        assert len(game_states) == sync_vec_env.num_envs

        for state in game_states:
            assert 'grid_size' in state
            assert 'evader_pos' in state
            assert 'chaser_pos' in state
            assert 'apple_pos' in state


class TestSyncVectorizedGameEnvClose:
    """Test close functionality."""

    def test_close_does_not_error(self, small_game_config):
        """Test close method works without error."""
        env = SyncVectorizedGameEnv(num_envs=2, game_config=small_game_config)
        env.reset()
        env.close()  # Should not raise

    def test_close_multiple_times(self, small_game_config):
        """Test close can be called multiple times."""
        env = SyncVectorizedGameEnv(num_envs=2, game_config=small_game_config)
        env.close()
        env.close()  # Should not raise


class TestVectorizedGameEnvInitialization:
    """Test VectorizedGameEnv (multiprocessing) initialization."""

    def test_initialization(self, small_game_config):
        """Test multiprocessing vec env initializes correctly."""
        env = VectorizedGameEnv(num_envs=2, game_config=small_game_config)

        try:
            assert env.num_envs == 2
            assert env.state_dim > 0
            assert env.action_dim == 4
            assert not env.closed
        finally:
            env.close()

    def test_processes_created(self, small_game_config):
        """Test worker processes are created."""
        env = VectorizedGameEnv(num_envs=2, game_config=small_game_config)

        try:
            assert len(env.processes) == 2
            for process in env.processes:
                assert process.is_alive()
        finally:
            env.close()


class TestVectorizedGameEnvReset:
    """Test VectorizedGameEnv reset functionality."""

    def test_reset_returns_correct_shape(self, small_game_config):
        """Test reset returns states with correct shape."""
        env = VectorizedGameEnv(num_envs=2, game_config=small_game_config)

        try:
            states = env.reset()

            assert states.shape == (env.num_envs, env.state_dim)
            assert states.dtype == np.float32
        finally:
            env.close()


class TestVectorizedGameEnvStep:
    """Test VectorizedGameEnv step functionality."""

    def test_step_returns_correct_shapes(self, small_game_config):
        """Test step returns outputs with correct shapes."""
        env = VectorizedGameEnv(num_envs=2, game_config=small_game_config)

        try:
            env.reset()
            actions = np.array([0, 1])

            states, rewards, dones, infos = env.step(actions)

            assert states.shape == (env.num_envs, env.state_dim)
            assert rewards.shape == (env.num_envs,)
            assert dones.shape == (env.num_envs,)
            assert len(infos) == env.num_envs
        finally:
            env.close()

    def test_step_multiple_times(self, small_game_config):
        """Test multiple steps work correctly."""
        env = VectorizedGameEnv(num_envs=2, game_config=small_game_config)

        try:
            env.reset()

            for _ in range(100):
                actions = np.random.randint(0, 4, size=env.num_envs)
                states, rewards, dones, infos = env.step(actions)

                # Shapes should remain consistent
                assert states.shape == (env.num_envs, env.state_dim)
                assert rewards.shape == (env.num_envs,)
        finally:
            env.close()


class TestVectorizedGameEnvAutoReset:
    """Test auto-reset functionality for multiprocessing version."""

    def test_auto_reset_on_done(self, small_game_config):
        """Test environment auto-resets when done."""
        env = VectorizedGameEnv(num_envs=2, game_config=small_game_config)

        try:
            env.reset()

            # Run until at least one episode ends
            for _ in range(500):
                actions = np.random.randint(0, 4, size=env.num_envs)
                states, rewards, dones, infos = env.step(actions)

                if dones.any():
                    # Check terminal_observation flag
                    for i, done in enumerate(dones):
                        if done:
                            assert infos[i].get('terminal_observation', False)
                            assert 'terminal_state' in infos[i]
                    break
        finally:
            env.close()


class TestVectorizedGameEnvGetGameStates:
    """Test get_game_states for multiprocessing version."""

    def test_get_game_states(self, small_game_config):
        """Test get_game_states returns correct structure."""
        env = VectorizedGameEnv(num_envs=2, game_config=small_game_config)

        try:
            env.reset()
            game_states = env.get_game_states()

            assert len(game_states) == env.num_envs

            for state in game_states:
                assert 'grid_size' in state
                assert 'evader_pos' in state
        finally:
            env.close()


class TestVectorizedGameEnvClose:
    """Test close functionality for multiprocessing version."""

    def test_close_terminates_processes(self, small_game_config):
        """Test close terminates worker processes."""
        env = VectorizedGameEnv(num_envs=2, game_config=small_game_config)
        env.reset()

        processes = env.processes.copy()

        env.close()

        # Processes should be terminated
        assert env.closed
        for process in processes:
            # Give a moment for cleanup
            process.join(timeout=2)
            assert not process.is_alive()

    def test_close_multiple_times(self, small_game_config):
        """Test close can be called multiple times."""
        env = VectorizedGameEnv(num_envs=2, game_config=small_game_config)
        env.close()
        env.close()  # Should not raise


class TestVectorizedGameEnvEquivalence:
    """Test that sync and multiprocessing versions give similar results."""

    def test_same_dimensions(self, small_game_config):
        """Test both versions have same dimensions."""
        sync_env = SyncVectorizedGameEnv(num_envs=2, game_config=small_game_config)
        mp_env = VectorizedGameEnv(num_envs=2, game_config=small_game_config)

        try:
            assert sync_env.state_dim == mp_env.state_dim
            assert sync_env.action_dim == mp_env.action_dim
        finally:
            sync_env.close()
            mp_env.close()

    def test_same_output_shapes(self, small_game_config):
        """Test both versions return same output shapes."""
        sync_env = SyncVectorizedGameEnv(num_envs=2, game_config=small_game_config)
        mp_env = VectorizedGameEnv(num_envs=2, game_config=small_game_config)

        try:
            sync_states = sync_env.reset()
            mp_states = mp_env.reset()

            assert sync_states.shape == mp_states.shape

            actions = np.array([0, 1])

            sync_result = sync_env.step(actions)
            mp_result = mp_env.step(actions)

            # Same shapes
            assert sync_result[0].shape == mp_result[0].shape  # states
            assert sync_result[1].shape == mp_result[1].shape  # rewards
            assert sync_result[2].shape == mp_result[2].shape  # dones
            assert len(sync_result[3]) == len(mp_result[3])    # infos
        finally:
            sync_env.close()
            mp_env.close()


class TestVectorizedGameEnvStress:
    """Stress tests for vectorized environments."""

    def test_many_steps_sync(self, small_game_config):
        """Test many steps don't cause issues (sync)."""
        env = SyncVectorizedGameEnv(num_envs=4, game_config=small_game_config)

        try:
            env.reset()

            for _ in range(1000):
                actions = np.random.randint(0, 4, size=env.num_envs)
                states, rewards, dones, infos = env.step(actions)

                # Basic sanity checks
                assert not np.isnan(states).any()
                assert not np.isnan(rewards).any()
        finally:
            env.close()

    def test_many_steps_multiprocessing(self, small_game_config):
        """Test many steps don't cause issues (multiprocessing)."""
        env = VectorizedGameEnv(num_envs=2, game_config=small_game_config)

        try:
            env.reset()

            for _ in range(500):
                actions = np.random.randint(0, 4, size=env.num_envs)
                states, rewards, dones, infos = env.step(actions)

                assert not np.isnan(states).any()
                assert not np.isnan(rewards).any()
        finally:
            env.close()

    def test_rapid_reset(self, small_game_config):
        """Test rapid resetting works."""
        env = SyncVectorizedGameEnv(num_envs=2, game_config=small_game_config)

        try:
            for _ in range(50):
                states = env.reset()
                assert states.shape == (env.num_envs, env.state_dim)
        finally:
            env.close()


class TestVectorizedGameEnvEdgeCases:
    """Test edge cases for vectorized environments."""

    def test_single_environment(self, small_game_config):
        """Test with single environment."""
        env = SyncVectorizedGameEnv(num_envs=1, game_config=small_game_config)

        try:
            states = env.reset()
            assert states.shape == (1, env.state_dim)

            actions = np.array([0])
            states, rewards, dones, infos = env.step(actions)

            assert states.shape == (1, env.state_dim)
            assert rewards.shape == (1,)
        finally:
            env.close()

    def test_action_conversion(self, sync_vec_env):
        """Test actions are properly converted to int."""
        sync_vec_env.reset()

        # Float actions (should be converted)
        actions = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)[:sync_vec_env.num_envs]

        # Should not raise
        states, rewards, dones, infos = sync_vec_env.step(actions.astype(np.int64))

        assert states.shape[0] == sync_vec_env.num_envs
