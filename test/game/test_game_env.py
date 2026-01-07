"""
Core GameEnv tests - testing basic environment functionality.
"""
import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'backend'))

from game_env import GameEnv, GameConfig


class TestGameEnvInitialization:
    """Test GameEnv initialization and reset."""

    def test_default_initialization(self):
        """Test environment initializes with default config."""
        env = GameEnv()
        assert env.grid_size == 75
        assert env.action_dim == 4
        assert env.state_dim == 3908  # 977 * 4 frames
        assert env.n_frames == 4
        assert env.view_size == 31

    def test_custom_config_initialization(self):
        """Test environment initializes with custom config."""
        config = GameConfig(grid_size=50, num_obstacles=30)
        env = GameEnv(config)
        assert env.grid_size == 50
        assert env.config.num_obstacles == 30

    def test_reset_returns_valid_state(self):
        """Test reset returns state with correct shape."""
        env = GameEnv()
        state = env.reset()
        assert isinstance(state, np.ndarray)
        assert state.shape == (env.state_dim,)
        assert state.dtype == np.float32

    def test_reset_with_seed_deterministic(self):
        """Test reset with same seed produces identical results."""
        env1 = GameEnv()
        env2 = GameEnv()

        state1 = env1.reset(seed=42)
        state2 = env2.reset(seed=42)

        np.testing.assert_array_equal(state1, state2)
        assert env1.evader_pos == env2.evader_pos
        assert env1.chaser_pos == env2.chaser_pos
        assert env1.apple_pos == env2.apple_pos

    def test_reset_different_seeds_different_results(self):
        """Test reset with different seeds produces different results."""
        env = GameEnv()
        state1 = env.reset(seed=42)
        pos1 = env.evader_pos.copy()

        state2 = env.reset(seed=123)
        pos2 = env.evader_pos.copy()

        # Very unlikely to be identical with different seeds
        assert not np.array_equal(state1, state2) or pos1 != pos2

    def test_reset_clears_game_state(self):
        """Test reset properly clears game state."""
        env = GameEnv()
        env.reset()

        # Take some steps
        for _ in range(10):
            env.step(0)

        # Reset and verify state cleared
        env.reset()
        assert env.steps == 0
        assert env.done == False
        assert env.caught == False
        assert env.apples_eaten == 0
        assert env.total_reward == 0.0
        assert env.consecutive_wall_hits == 0
        assert env.consecutive_stuck == 0


class TestGameEnvStep:
    """Test step function and game logic."""

    def test_step_returns_correct_tuple(self):
        """Test step returns (state, reward, done, info)."""
        env = GameEnv()
        env.reset()
        result = env.step(0)

        assert len(result) == 4
        state, reward, done, info = result
        assert isinstance(state, np.ndarray)
        assert isinstance(reward, float)
        assert isinstance(done, bool)
        assert isinstance(info, dict)

    def test_step_increments_step_counter(self):
        """Test step counter increases."""
        env = GameEnv()
        env.reset()

        for i in range(5):
            _, _, _, info = env.step(0)
            assert info['steps'] == i + 1

    def test_step_invalid_action_raises_error(self):
        """Test invalid action raises ValueError."""
        env = GameEnv()
        env.reset()

        with pytest.raises(ValueError, match="Invalid action"):
            env.step(5)

        with pytest.raises(ValueError, match="Invalid action"):
            env.step(-1)

    def test_step_after_done_raises_error(self):
        """Test calling step after done raises RuntimeError."""
        env = GameEnv()
        env.reset()
        env.done = True

        with pytest.raises(RuntimeError, match="Episode is done"):
            env.step(0)

    def test_all_actions_valid(self):
        """Test all 4 actions are valid."""
        env = GameEnv()
        for action in range(4):
            env.reset()
            state, reward, done, info = env.step(action)
            assert state is not None

    def test_step_updates_frame_history(self):
        """Test frame history updates after step."""
        env = GameEnv()
        env.reset()
        initial_history = [f.copy() for f in env.frame_history]

        env.step(0)

        # Frame history should have changed
        history_changed = False
        for i, frame in enumerate(env.frame_history):
            if not np.array_equal(frame, initial_history[i]):
                history_changed = True
                break
        assert history_changed


class TestGameEnvState:
    """Test state representation."""

    def test_state_dimension_consistency(self):
        """Test state dimension is consistent across steps."""
        env = GameEnv()
        state = env.reset()
        assert state.shape == (env.state_dim,)

        for _ in range(10):
            state, _, done, _ = env.step(np.random.randint(0, 4))
            assert state.shape == (env.state_dim,)
            if done:
                break

    def test_state_values_normalized(self):
        """Test state values are in reasonable range."""
        env = GameEnv()
        state = env.reset()

        # Most values should be normalized to [0, 1] range
        # Local view is normalized by /3.0, so max is ~1
        assert state.min() >= -1.0
        assert state.max() <= 3.0  # Direction vectors can be negative

    def test_single_frame_dimension(self):
        """Test single frame has correct dimension."""
        env = GameEnv()
        env.reset()
        frame = env._get_single_frame()

        expected_dim = 6 + 4 + 2 + 4 + 31 * 31  # 977
        assert frame.shape == (expected_dim,)
        assert env.single_frame_dim == expected_dim

    def test_frame_stacking(self):
        """Test frame stacking works correctly."""
        env = GameEnv()
        env.reset()

        assert len(env.frame_history) == env.n_frames
        for frame in env.frame_history:
            assert frame.shape == (env.single_frame_dim,)


class TestGameEnvInfo:
    """Test info dictionary returned by step."""

    def test_info_contains_required_keys(self):
        """Test info dict contains all required keys."""
        env = GameEnv()
        env.reset()
        _, _, _, info = env.step(0)

        required_keys = [
            'steps', 'caught', 'evader_pos', 'chaser_pos',
            'apple_pos', 'apples_eaten', 'ate_apple',
            'total_reward', 'consecutive_wall_hits', 'consecutive_stuck'
        ]
        for key in required_keys:
            assert key in info, f"Missing key: {key}"

    def test_info_positions_are_copies(self):
        """Test info positions are copies, not references."""
        env = GameEnv()
        env.reset()
        _, _, _, info = env.step(0)

        original_pos = info['evader_pos'].copy()
        env.step(1)

        # Original info should not be modified
        assert info['evader_pos'] == original_pos


class TestGameEnvGetGameState:
    """Test get_game_state method for visualization."""

    def test_get_game_state_returns_dict(self):
        """Test get_game_state returns proper dict."""
        env = GameEnv()
        env.reset()
        state = env.get_game_state()

        assert isinstance(state, dict)
        required_keys = [
            'grid_size', 'obstacles', 'evader_pos', 'chaser_pos',
            'apple_pos', 'steps', 'done', 'caught', 'apples_eaten',
            'total_reward'
        ]
        for key in required_keys:
            assert key in state

    def test_get_game_state_obstacles_is_list(self):
        """Test obstacles is converted to list for JSON serialization."""
        env = GameEnv()
        env.reset()
        state = env.get_game_state()

        assert isinstance(state['obstacles'], list)
        assert len(state['obstacles']) == env.grid_size


class TestManhattanDistance:
    """Test Manhattan distance calculation."""

    def test_manhattan_distance_same_position(self):
        """Test distance to same position is 0."""
        env = GameEnv()
        env.reset()
        dist = env._manhattan_distance([5, 5], [5, 5])
        assert dist == 0

    def test_manhattan_distance_horizontal(self):
        """Test horizontal distance calculation."""
        env = GameEnv()
        env.reset()
        dist = env._manhattan_distance([0, 0], [0, 10])
        assert dist == 10

    def test_manhattan_distance_vertical(self):
        """Test vertical distance calculation."""
        env = GameEnv()
        env.reset()
        dist = env._manhattan_distance([0, 0], [10, 0])
        assert dist == 10

    def test_manhattan_distance_diagonal(self):
        """Test diagonal distance calculation."""
        env = GameEnv()
        env.reset()
        dist = env._manhattan_distance([0, 0], [3, 4])
        assert dist == 7

    def test_manhattan_distance_symmetry(self):
        """Test distance is symmetric."""
        env = GameEnv()
        env.reset()
        dist1 = env._manhattan_distance([1, 2], [5, 8])
        dist2 = env._manhattan_distance([5, 8], [1, 2])
        assert dist1 == dist2


class TestCanMove:
    """Test _can_move validation."""

    def test_can_move_empty_cell(self):
        """Test can move to empty cell."""
        env = GameEnv()
        env.reset()
        # Find an empty cell
        for x in range(env.grid_size):
            for y in range(env.grid_size):
                if env.grid[x, y] == 0:
                    assert env._can_move(x, y) == True
                    return

    def test_can_move_obstacle_cell(self):
        """Test cannot move to obstacle."""
        env = GameEnv()
        env.reset()
        # Find an obstacle
        for x in range(env.grid_size):
            for y in range(env.grid_size):
                if env.grid[x, y] == 1:
                    assert env._can_move(x, y) == False
                    return

    def test_can_move_out_of_bounds_negative(self):
        """Test cannot move to negative coordinates."""
        env = GameEnv()
        env.reset()
        assert env._can_move(-1, 0) == False
        assert env._can_move(0, -1) == False
        assert env._can_move(-1, -1) == False

    def test_can_move_out_of_bounds_positive(self):
        """Test cannot move beyond grid size."""
        env = GameEnv()
        env.reset()
        assert env._can_move(env.grid_size, 0) == False
        assert env._can_move(0, env.grid_size) == False
        assert env._can_move(env.grid_size, env.grid_size) == False


class TestMaxSteps:
    """Test max_steps game termination."""

    def test_max_steps_zero_unlimited(self):
        """Test max_steps=0 means unlimited steps."""
        config = GameConfig(max_steps=0, grid_size=20, num_obstacles=5)
        env = GameEnv(config)
        env.reset()

        # Run many steps without hitting max
        for _ in range(500):
            _, _, done, _ = env.step(np.random.randint(0, 4))
            if done:
                # Should only end from being caught or stuck
                assert env.caught or env.consecutive_stuck > len(env.config.stuck_penalty_sequence)
                break

    def test_max_steps_terminates_game(self):
        """Test game ends at max_steps."""
        config = GameConfig(max_steps=10, grid_size=20, num_obstacles=5)
        env = GameEnv(config)
        env.reset()

        # Ensure evader and chaser are far apart
        env.evader_pos = [0, 0]
        env.chaser_pos = [19, 19]
        env.grid[0, 0] = 0
        env.grid[19, 19] = 0

        for i in range(15):
            _, _, done, info = env.step(np.random.randint(0, 4))
            if done:
                # Should end at or before max_steps
                assert info['steps'] <= 10
                break
