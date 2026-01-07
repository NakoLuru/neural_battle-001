"""
GameConfig tests - testing configuration and parameter handling.
"""
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'backend'))

from game_env import GameConfig, GameEnv


class TestGameConfigDefaults:
    """Test default configuration values."""

    def test_default_grid_size(self):
        """Test default grid size is 75."""
        config = GameConfig()
        assert config.grid_size == 75

    def test_default_num_obstacles(self):
        """Test default number of obstacles."""
        config = GameConfig()
        assert config.num_obstacles == 80

    def test_default_max_steps(self):
        """Test default max_steps is 0 (unlimited)."""
        config = GameConfig()
        assert config.max_steps == 0

    def test_default_chaser_speed(self):
        """Test default chaser speed."""
        config = GameConfig()
        assert config.chaser_speed == 0.8

    def test_default_rewards(self):
        """Test default reward values."""
        config = GameConfig()
        assert config.apple_reward == 600.0
        assert config.caught_penalty == -100.0
        assert config.step_penalty == -0.1
        assert config.wall_penalty == -5.0

    def test_default_distance_coefficients(self):
        """Test default distance shaping coefficients."""
        config = GameConfig()
        assert config.apple_distance_coef == 0.5
        assert config.chaser_distance_coef == 0.3

    def test_default_consecutive_penalties(self):
        """Test default consecutive penalty settings."""
        config = GameConfig()
        assert config.consecutive_wall_multiplier == 1.5
        assert config.consecutive_wall_max == 10
        assert config.stuck_end_penalty == -16.0
        assert config.valid_move_reward == 0.2

    def test_default_stuck_penalty_sequence(self):
        """Test default stuck penalty sequence."""
        config = GameConfig()
        assert config.stuck_penalty_sequence == (-1, -2, -3, -4, -6, -8, -10, -12)

    def test_default_apple_near_chaser(self):
        """Test default apple spawn mode."""
        config = GameConfig()
        assert config.apple_near_chaser == False


class TestGameConfigCustom:
    """Test custom configuration values."""

    def test_custom_grid_size(self):
        """Test custom grid size."""
        config = GameConfig(grid_size=100)
        assert config.grid_size == 100

    def test_custom_rewards(self):
        """Test custom reward values."""
        config = GameConfig(
            apple_reward=1000.0,
            caught_penalty=-500.0,
            step_penalty=-0.5
        )
        assert config.apple_reward == 1000.0
        assert config.caught_penalty == -500.0
        assert config.step_penalty == -0.5

    def test_custom_chaser_speed(self):
        """Test custom chaser speed."""
        config = GameConfig(chaser_speed=0.5)
        assert config.chaser_speed == 0.5

    def test_custom_max_steps(self):
        """Test custom max steps."""
        config = GameConfig(max_steps=1000)
        assert config.max_steps == 1000

    def test_custom_apple_near_chaser(self):
        """Test apple near chaser mode."""
        config = GameConfig(apple_near_chaser=True)
        assert config.apple_near_chaser == True


class TestConfigAppliedToEnv:
    """Test configuration is properly applied to environment."""

    def test_grid_size_applied(self):
        """Test grid size is applied to environment."""
        config = GameConfig(grid_size=50)
        env = GameEnv(config)
        assert env.grid_size == 50
        assert env.grid.shape == (50, 50)

    def test_obstacles_count_applied(self):
        """Test obstacle count is applied."""
        config = GameConfig(grid_size=50, num_obstacles=20)
        env = GameEnv(config)
        env.reset()
        obstacle_count = (env.grid == 1).sum()
        # Should have approximately num_obstacles (may be less if placement fails)
        assert obstacle_count <= config.num_obstacles
        assert obstacle_count > 0

    def test_rewards_applied(self):
        """Test reward values are used in calculations."""
        config = GameConfig(
            grid_size=20,
            num_obstacles=0,
            step_penalty=-1.0
        )
        env = GameEnv(config)
        env.reset()

        # Move evader to safe position
        env.evader_pos = [5, 5]
        env.chaser_pos = [15, 15]
        env.apple_pos = [0, 0]
        env.prev_evader_pos = [5, 4]  # Different to avoid stuck penalty
        env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
        env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)

        _, reward, _, _ = env.step(1)  # Move down

        # Reward should include step_penalty (-1.0)
        # The exact reward depends on distance shaping
        assert reward < 0  # Step penalty should make it negative overall


class TestConfigEdgeCases:
    """Test edge cases in configuration."""

    def test_small_grid_size(self):
        """Test with small grid size."""
        config = GameConfig(grid_size=10, num_obstacles=5)
        env = GameEnv(config)
        state = env.reset()
        assert state is not None
        assert env.grid_size == 10

    def test_zero_obstacles(self):
        """Test with zero obstacles."""
        config = GameConfig(grid_size=30, num_obstacles=0)
        env = GameEnv(config)
        env.reset()
        obstacle_count = (env.grid == 1).sum()
        assert obstacle_count == 0

    def test_many_obstacles(self):
        """Test with many obstacles."""
        config = GameConfig(grid_size=50, num_obstacles=500)
        env = GameEnv(config)
        env.reset()
        # Should still be able to reset (find positions)
        assert env.evader_pos is not None
        assert env.chaser_pos is not None

    def test_chaser_speed_zero(self):
        """Test chaser with zero optimal movement probability."""
        config = GameConfig(grid_size=30, num_obstacles=10, chaser_speed=0.0)
        env = GameEnv(config)
        env.reset()
        # Chaser should always move randomly
        assert env.config.chaser_speed == 0.0

    def test_chaser_speed_one(self):
        """Test chaser with 100% optimal movement."""
        config = GameConfig(grid_size=30, num_obstacles=10, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()
        assert env.config.chaser_speed == 1.0


class TestConfigStuckPenaltySequence:
    """Test stuck penalty sequence configuration."""

    def test_custom_stuck_penalty_sequence(self):
        """Test custom stuck penalty sequence."""
        custom_seq = (-2, -4, -8)
        config = GameConfig(stuck_penalty_sequence=custom_seq)
        assert config.stuck_penalty_sequence == custom_seq

    def test_stuck_penalty_sequence_length(self):
        """Test default sequence has expected length."""
        config = GameConfig()
        assert len(config.stuck_penalty_sequence) == 8

    def test_stuck_penalties_are_negative(self):
        """Test all stuck penalties are negative."""
        config = GameConfig()
        for penalty in config.stuck_penalty_sequence:
            assert penalty < 0


class TestConfigConsecutiveWall:
    """Test consecutive wall penalty configuration."""

    def test_custom_consecutive_wall_multiplier(self):
        """Test custom consecutive wall multiplier."""
        config = GameConfig(consecutive_wall_multiplier=2.0)
        assert config.consecutive_wall_multiplier == 2.0

    def test_custom_consecutive_wall_max(self):
        """Test custom consecutive wall max."""
        config = GameConfig(consecutive_wall_max=5)
        assert config.consecutive_wall_max == 5

    def test_wall_penalty_is_negative(self):
        """Test wall penalty is negative."""
        config = GameConfig()
        assert config.wall_penalty < 0
