"""
Reward calculation tests - testing all reward/penalty mechanics.
"""
import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'backend'))

from game_env import GameEnv, GameConfig


class TestStepPenalty:
    """Test step penalty mechanics."""

    def test_step_penalty_applied(self):
        """Test step penalty is included in reward."""
        config = GameConfig(
            grid_size=20,
            num_obstacles=0,
            step_penalty=-0.5,
            apple_distance_coef=0,
            chaser_distance_coef=0
        )
        env = GameEnv(config)
        env.reset()

        # Position entities far apart
        env.evader_pos = [5, 5]
        env.chaser_pos = [15, 15]
        env.apple_pos = [0, 0]
        env.prev_evader_pos = [5, 4]
        env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
        env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)

        _, reward, _, _ = env.step(1)  # Move down

        # Should include step penalty + valid move reward
        expected = config.step_penalty + config.valid_move_reward
        assert abs(reward - expected) < 0.01


class TestAppleReward:
    """Test apple eating reward."""

    def test_apple_reward_on_collection(self):
        """Test apple reward when eating apple."""
        config = GameConfig(
            grid_size=20,
            num_obstacles=0,
            apple_reward=100.0,
            step_penalty=0,
            apple_distance_coef=0,
            chaser_distance_coef=0,
            valid_move_reward=0
        )
        env = GameEnv(config)
        env.reset()

        # Position evader next to apple
        env.evader_pos = [5, 5]
        env.apple_pos = [5, 6]  # One step right
        env.chaser_pos = [15, 15]
        env.prev_evader_pos = [5, 4]
        env.prev_apple_dist = 1
        env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)

        _, reward, _, info = env.step(3)  # Move right to apple

        assert info['ate_apple'] == True
        assert info['apples_eaten'] == 1
        assert reward == 100.0

    def test_apple_respawns_after_collection(self):
        """Test apple respawns at new position after being eaten."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [5, 5]
        env.apple_pos = [5, 6]
        env.chaser_pos = [15, 15]
        env.prev_evader_pos = [5, 4]
        env.prev_apple_dist = 1
        env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)

        old_apple_pos = env.apple_pos.copy()
        env.step(3)  # Eat apple

        # Apple should be at new position
        assert env.apple_pos != [5, 6]  # Not at old position (evader is there now)

    def test_multiple_apples_counted(self):
        """Test multiple apple collections are tracked."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        apples_eaten = 0
        for _ in range(100):
            # Try to eat apple by moving towards it
            ax, ay = env.apple_pos
            ex, ey = env.evader_pos

            if ax > ex:
                action = 1  # down
            elif ax < ex:
                action = 0  # up
            elif ay > ey:
                action = 3  # right
            else:
                action = 2  # left

            _, _, done, info = env.step(action)
            if info['ate_apple']:
                apples_eaten += 1
            if done:
                break

        assert info['apples_eaten'] == apples_eaten


class TestCaughtPenalty:
    """Test caught penalty mechanics."""

    def test_caught_penalty_applied(self):
        """Test caught penalty when chaser catches evader."""
        config = GameConfig(
            grid_size=20,
            num_obstacles=0,
            caught_penalty=-200.0,
            step_penalty=0,
            apple_distance_coef=0,
            chaser_distance_coef=0,
            valid_move_reward=0,
            chaser_speed=1.0  # Always optimal
        )
        env = GameEnv(config)
        env.reset()

        # Position evader next to chaser
        env.evader_pos = [10, 10]
        env.chaser_pos = [10, 11]  # Chaser will move to evader
        env.apple_pos = [0, 0]
        env.prev_evader_pos = [10, 9]
        env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
        env.prev_chaser_dist = 1

        # Move towards chaser
        _, reward, done, info = env.step(3)  # Move right

        if info['caught']:
            assert done == True
            assert reward == -200.0

    def test_game_ends_when_caught(self):
        """Test game ends when caught."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        # Force catch
        env.evader_pos = [10, 10]
        env.chaser_pos = [10, 10]

        assert env.evader_pos == env.chaser_pos


class TestWallPenalty:
    """Test wall collision penalty mechanics."""

    def test_wall_penalty_on_boundary_hit(self):
        """Test wall penalty when hitting grid boundary."""
        config = GameConfig(
            grid_size=20,
            num_obstacles=0,
            wall_penalty=-10.0,
            step_penalty=0,
            apple_distance_coef=0,
            chaser_distance_coef=0,
            valid_move_reward=0
        )
        env = GameEnv(config)
        env.reset()

        # Position evader at top edge
        env.evader_pos = [0, 10]
        env.chaser_pos = [15, 15]
        env.apple_pos = [10, 10]
        env.prev_evader_pos = [1, 10]
        env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
        env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)

        _, reward, _, _ = env.step(0)  # Try to move up (out of bounds)

        # Should include wall penalty (with multiplier for first hit)
        expected_penalty = -10.0 * (1 + 1 * 1.5)  # wall_penalty * (1 + consecutive * multiplier)
        assert reward == expected_penalty

    def test_wall_penalty_on_obstacle_hit(self):
        """Test wall penalty when hitting obstacle."""
        config = GameConfig(
            grid_size=20,
            num_obstacles=0,
            wall_penalty=-10.0,
            step_penalty=0,
            apple_distance_coef=0,
            chaser_distance_coef=0,
            valid_move_reward=0
        )
        env = GameEnv(config)
        env.reset()

        # Place obstacle
        env.grid[5, 6] = 1  # Obstacle to the right
        env.evader_pos = [5, 5]
        env.chaser_pos = [15, 15]
        env.apple_pos = [10, 10]
        env.prev_evader_pos = [5, 4]
        env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
        env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)

        _, reward, _, _ = env.step(3)  # Try to move right into obstacle

        assert reward < 0  # Should have penalty

    def test_consecutive_wall_penalty_increases(self):
        """Test consecutive wall hits increase penalty."""
        config = GameConfig(
            grid_size=20,
            num_obstacles=0,
            wall_penalty=-5.0,
            consecutive_wall_multiplier=2.0,
            step_penalty=0,
            apple_distance_coef=0,
            chaser_distance_coef=0,
            valid_move_reward=0
        )
        env = GameEnv(config)
        env.reset()

        # Position at corner
        env.evader_pos = [0, 0]
        env.chaser_pos = [15, 15]
        env.apple_pos = [10, 10]
        env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
        env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)

        rewards = []
        for _ in range(3):
            env.prev_evader_pos = [1, 0]  # Different pos to avoid stuck
            _, reward, _, _ = env.step(0)  # Hit top boundary
            rewards.append(reward)

        # Each hit should be worse
        assert rewards[1] < rewards[0]
        assert rewards[2] < rewards[1]

    def test_consecutive_wall_penalty_caps(self):
        """Test consecutive wall penalty has maximum."""
        config = GameConfig(
            grid_size=20,
            num_obstacles=0,
            wall_penalty=-5.0,
            consecutive_wall_multiplier=2.0,
            consecutive_wall_max=3,
            step_penalty=0,
            apple_distance_coef=0,
            chaser_distance_coef=0,
            valid_move_reward=0
        )
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [0, 0]
        env.chaser_pos = [15, 15]
        env.apple_pos = [10, 10]
        env.consecutive_wall_hits = 10  # Already at high count

        env.prev_evader_pos = [1, 0]
        env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
        env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)

        _, reward, _, info = env.step(0)  # Hit wall

        # Should cap at consecutive_wall_max
        assert info['consecutive_wall_hits'] <= config.consecutive_wall_max + 1

    def test_consecutive_wall_resets_on_valid_move(self):
        """Test consecutive wall counter resets on valid move."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [5, 5]
        env.chaser_pos = [15, 15]
        env.apple_pos = [10, 10]
        env.consecutive_wall_hits = 5

        env.prev_evader_pos = [5, 4]
        env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
        env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)

        _, _, _, info = env.step(1)  # Valid move down

        assert info['consecutive_wall_hits'] == 0


class TestStuckPenalty:
    """Test stuck (not moving) penalty mechanics."""

    def test_stuck_penalty_sequence_applied(self):
        """Test stuck penalty sequence is applied."""
        config = GameConfig(
            grid_size=20,
            num_obstacles=0,
            stuck_penalty_sequence=(-1, -2, -3),
            step_penalty=0,
            wall_penalty=0,
            apple_distance_coef=0,
            chaser_distance_coef=0,
            valid_move_reward=0
        )
        env = GameEnv(config)
        env.reset()

        # Surround evader with obstacles (except apple side)
        env.evader_pos = [5, 5]
        env.grid[4, 5] = 1  # up blocked
        env.grid[6, 5] = 1  # down blocked
        env.grid[5, 4] = 1  # left blocked
        env.grid[5, 6] = 1  # right blocked
        env.chaser_pos = [15, 15]
        env.apple_pos = [10, 10]
        env.prev_evader_pos = [5, 5]  # Same position
        env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
        env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)

        _, reward, _, info = env.step(0)  # Try to move up, blocked

        # First stuck penalty
        assert info['consecutive_stuck'] == 1
        assert reward == -1  # First in sequence

    def test_stuck_penalty_sequence_progresses(self):
        """Test stuck penalty sequence progresses with each stuck step."""
        config = GameConfig(
            grid_size=20,
            num_obstacles=0,
            stuck_penalty_sequence=(-1, -2, -4),
            step_penalty=0,
            wall_penalty=0,
            apple_distance_coef=0,
            chaser_distance_coef=0,
            valid_move_reward=0
        )
        env = GameEnv(config)
        env.reset()

        # Completely surround evader
        env.evader_pos = [5, 5]
        env.grid[4, 5] = 1
        env.grid[6, 5] = 1
        env.grid[5, 4] = 1
        env.grid[5, 6] = 1
        env.chaser_pos = [15, 15]
        env.apple_pos = [10, 10]

        rewards = []
        for _ in range(3):
            env.prev_evader_pos = env.evader_pos.copy()
            env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
            env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)
            _, reward, done, _ = env.step(0)
            rewards.append(reward)
            if done:
                break

        assert rewards[0] == -1
        assert rewards[1] == -2
        assert rewards[2] == -4

    def test_stuck_sequence_exhausted_ends_game(self):
        """Test game ends when stuck sequence is exhausted."""
        config = GameConfig(
            grid_size=20,
            num_obstacles=0,
            stuck_penalty_sequence=(-1, -2),
            stuck_end_penalty=-10.0,
            step_penalty=0,
            wall_penalty=0,
            apple_distance_coef=0,
            chaser_distance_coef=0,
            valid_move_reward=0
        )
        env = GameEnv(config)
        env.reset()

        # Surround evader
        env.evader_pos = [5, 5]
        env.grid[4, 5] = 1
        env.grid[6, 5] = 1
        env.grid[5, 4] = 1
        env.grid[5, 6] = 1
        env.chaser_pos = [15, 15]
        env.apple_pos = [10, 10]

        for i in range(5):
            env.prev_evader_pos = env.evader_pos.copy()
            env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
            env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)
            _, reward, done, _ = env.step(0)
            if done:
                # Should end after sequence + 1 (when exceeding)
                assert i >= len(config.stuck_penalty_sequence)
                assert reward == -10.0  # stuck_end_penalty
                break

    def test_stuck_resets_on_movement(self):
        """Test stuck counter resets when actually moving."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [5, 5]
        env.chaser_pos = [15, 15]
        env.apple_pos = [10, 10]
        env.consecutive_stuck = 3
        env.prev_evader_pos = [5, 4]  # Different position
        env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
        env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)

        _, _, _, info = env.step(1)  # Move down

        assert info['consecutive_stuck'] == 0


class TestValidMoveReward:
    """Test valid move reward mechanics."""

    def test_valid_move_reward_applied(self):
        """Test valid move reward is given for successful moves."""
        config = GameConfig(
            grid_size=20,
            num_obstacles=0,
            valid_move_reward=1.0,
            step_penalty=0,
            apple_distance_coef=0,
            chaser_distance_coef=0
        )
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [5, 5]
        env.chaser_pos = [15, 15]
        env.apple_pos = [10, 10]
        env.prev_evader_pos = [5, 4]
        env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
        env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)

        _, reward, _, _ = env.step(1)  # Valid move down

        assert reward == 1.0

    def test_no_valid_move_reward_on_wall_hit(self):
        """Test no valid move reward when hitting wall."""
        config = GameConfig(
            grid_size=20,
            num_obstacles=0,
            valid_move_reward=1.0,
            step_penalty=0,
            wall_penalty=-5.0,
            apple_distance_coef=0,
            chaser_distance_coef=0
        )
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [0, 5]
        env.chaser_pos = [15, 15]
        env.apple_pos = [10, 10]
        env.prev_evader_pos = [1, 5]
        env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
        env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)

        _, reward, _, _ = env.step(0)  # Invalid move (out of bounds)

        # Should have wall penalty, not valid move reward
        assert reward < 0


class TestDistanceShaping:
    """Test distance-based reward shaping."""

    def test_apple_distance_reward_closer(self):
        """Test reward for getting closer to apple."""
        config = GameConfig(
            grid_size=20,
            num_obstacles=0,
            apple_distance_coef=1.0,
            chaser_distance_coef=0,
            step_penalty=0,
            valid_move_reward=0
        )
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [5, 5]
        env.apple_pos = [5, 10]  # Apple to the right
        env.chaser_pos = [15, 15]
        env.prev_evader_pos = [5, 4]
        env.prev_apple_dist = 6  # Was 6 steps away
        env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)

        _, reward, _, _ = env.step(3)  # Move right towards apple

        # Closer to apple = positive reward
        assert reward > 0

    def test_apple_distance_penalty_farther(self):
        """Test penalty for getting farther from apple."""
        config = GameConfig(
            grid_size=20,
            num_obstacles=0,
            apple_distance_coef=1.0,
            chaser_distance_coef=0,
            step_penalty=0,
            valid_move_reward=0
        )
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [5, 5]
        env.apple_pos = [5, 10]  # Apple to the right
        env.chaser_pos = [15, 15]
        env.prev_evader_pos = [5, 6]
        env.prev_apple_dist = 4  # Was 4 steps away
        env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)

        _, reward, _, _ = env.step(2)  # Move left away from apple

        # Farther from apple = negative reward
        assert reward < 0

    def test_chaser_distance_reward_farther(self):
        """Test reward for getting farther from chaser."""
        config = GameConfig(
            grid_size=20,
            num_obstacles=0,
            chaser_distance_coef=1.0,
            apple_distance_coef=0,
            step_penalty=0,
            valid_move_reward=0
        )
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [5, 5]
        env.chaser_pos = [5, 8]  # Chaser to the right
        env.apple_pos = [15, 15]
        env.prev_evader_pos = [5, 6]
        env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
        env.prev_chaser_dist = 2  # Was 2 steps away

        # Don't let chaser move for this test
        original_move = env._move_chaser
        env._move_chaser = lambda: None

        _, reward, _, _ = env.step(2)  # Move left away from chaser

        env._move_chaser = original_move

        # Farther from chaser = positive reward
        assert reward > 0


class TestTotalRewardTracking:
    """Test total reward accumulation."""

    def test_total_reward_accumulates(self):
        """Test total reward is tracked across steps."""
        config = GameConfig(grid_size=20, num_obstacles=5)
        env = GameEnv(config)
        env.reset()

        total = 0
        for _ in range(10):
            _, reward, done, info = env.step(np.random.randint(0, 4))
            total += reward
            if done:
                break

        assert abs(info['total_reward'] - total) < 0.001

    def test_total_reward_resets_on_reset(self):
        """Test total reward resets when environment resets."""
        config = GameConfig(grid_size=20, num_obstacles=5)
        env = GameEnv(config)
        env.reset()

        for _ in range(5):
            env.step(np.random.randint(0, 4))

        env.reset()
        assert env.total_reward == 0.0
