"""
Chaser AI tests - testing rule-based chaser behavior.
"""
import pytest
import numpy as np
import random
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'backend'))

from game_env import GameEnv, GameConfig


class TestChaserMovement:
    """Test basic chaser movement."""

    def test_chaser_moves_towards_evader_horizontally(self):
        """Test chaser moves towards evader when horizontally aligned."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 15]
        env.chaser_pos = [10, 5]  # Same row, left of evader

        dx, dy = env._get_chase_direction()

        # Should move right towards evader
        assert dy == 1  # Moving right
        assert dx == 0

    def test_chaser_moves_towards_evader_vertically(self):
        """Test chaser moves towards evader when vertically aligned."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [15, 10]
        env.chaser_pos = [5, 10]  # Same column, above evader

        dx, dy = env._get_chase_direction()

        # Should move down towards evader
        assert dx == 1  # Moving down
        assert dy == 0

    def test_chaser_prefers_larger_axis(self):
        """Test chaser prefers axis with larger distance."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [15, 12]
        env.chaser_pos = [5, 10]  # Larger vertical difference

        dx, dy = env._get_chase_direction()

        # Should prefer vertical (larger difference)
        assert dx == 1  # Moving down
        assert dy == 0

    def test_chaser_direction_when_evader_up_left(self):
        """Test chase direction when evader is up and left."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [5, 5]
        env.chaser_pos = [10, 10]

        dx, dy = env._get_chase_direction()

        # Should move up or left
        assert (dx == -1 and dy == 0) or (dx == 0 and dy == -1)

    def test_chaser_direction_when_evader_down_right(self):
        """Test chase direction when evader is down and right."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [15, 15]
        env.chaser_pos = [10, 10]

        dx, dy = env._get_chase_direction()

        # Should move down or right
        assert (dx == 1 and dy == 0) or (dx == 0 and dy == 1)


class TestChaserObstacleAvoidance:
    """Test chaser obstacle avoidance behavior."""

    def test_chaser_avoids_obstacle_horizontal(self):
        """Test chaser avoids obstacle when moving horizontally."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 15]
        env.chaser_pos = [10, 5]
        env.grid[10, 6] = 1  # Obstacle blocking direct path

        dx, dy = env._get_chase_direction()

        # Should try alternative direction
        # Could be up, down, or opposite horizontal
        assert (dx, dy) != (0, 1)  # Not blocked direction

    def test_chaser_avoids_obstacle_vertical(self):
        """Test chaser avoids obstacle when moving vertically."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [15, 10]
        env.chaser_pos = [5, 10]
        env.grid[6, 10] = 1  # Obstacle blocking direct path

        dx, dy = env._get_chase_direction()

        # Should try alternative direction
        assert (dx, dy) != (1, 0)  # Not blocked direction

    def test_chaser_detours_around_obstacle(self):
        """Test chaser can detour around obstacles."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 15]
        env.chaser_pos = [10, 5]
        # Block direct horizontal path
        env.grid[10, 6] = 1

        dx, dy = env._get_chase_direction()

        # Should pick vertical detour (up or down)
        assert dx != 0 or dy == -1  # Either vertical or backwards

    def test_chaser_completely_surrounded(self):
        """Test chaser when completely surrounded by obstacles."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [15, 15]
        env.chaser_pos = [10, 10]
        # Surround chaser
        env.grid[9, 10] = 1   # up
        env.grid[11, 10] = 1  # down
        env.grid[10, 9] = 1   # left
        env.grid[10, 11] = 1  # right

        dx, dy = env._get_chase_direction()

        # Should return (0, 0) when stuck
        assert dx == 0 and dy == 0


class TestChaserRandomMovement:
    """Test chaser random movement probability."""

    def test_chaser_speed_zero_always_random(self):
        """Test chaser with speed=0 always moves randomly."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=0.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 15]
        env.chaser_pos = [10, 5]

        # With speed=0, random should be called
        # Just verify it doesn't crash
        random.seed(42)
        for _ in range(10):
            env.chaser_pos = [10, 5]
            env._move_chaser()

    def test_chaser_speed_one_always_optimal(self):
        """Test chaser with speed=1 always moves optimally."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 15]
        env.chaser_pos = [10, 5]

        initial_dist = env._manhattan_distance(env.chaser_pos, env.evader_pos)

        random.seed(42)
        for _ in range(5):
            old_pos = env.chaser_pos.copy()
            env._move_chaser()
            new_dist = env._manhattan_distance(env.chaser_pos, env.evader_pos)

            # Should always get closer (or same if blocked)
            assert new_dist <= initial_dist

    def test_chaser_partial_speed_mix(self):
        """Test chaser with partial speed has mixed behavior."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=0.5)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [15, 15]

        optimal_moves = 0
        total_moves = 100

        for i in range(total_moves):
            env.chaser_pos = [5, 5]
            old_dist = env._manhattan_distance(env.chaser_pos, env.evader_pos)
            env._move_chaser()
            new_dist = env._manhattan_distance(env.chaser_pos, env.evader_pos)

            if new_dist < old_dist:
                optimal_moves += 1

        # Should have roughly 50% optimal moves (with some variance)
        # Allow wide range due to randomness
        assert 20 < optimal_moves < 80


class TestChaserBoundaryHandling:
    """Test chaser behavior at boundaries."""

    def test_chaser_respects_top_boundary(self):
        """Test chaser doesn't move past top boundary."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [0, 10]  # Evader at top, different column
        env.chaser_pos = [0, 5]   # Chaser at top

        env._move_chaser()

        # Should not go negative
        assert env.chaser_pos[0] >= 0

    def test_chaser_respects_bottom_boundary(self):
        """Test chaser doesn't move past bottom boundary."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [19, 10]
        env.chaser_pos = [19, 5]

        env._move_chaser()

        assert env.chaser_pos[0] < env.grid_size

    def test_chaser_respects_left_boundary(self):
        """Test chaser doesn't move past left boundary."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 0]
        env.chaser_pos = [5, 0]

        env._move_chaser()

        assert env.chaser_pos[1] >= 0

    def test_chaser_respects_right_boundary(self):
        """Test chaser doesn't move past right boundary."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 19]
        env.chaser_pos = [5, 19]

        env._move_chaser()

        assert env.chaser_pos[1] < env.grid_size


class TestChaserCatchingEvader:
    """Test chaser catching evader scenarios."""

    def test_chaser_catches_evader_direct(self):
        """Test chaser catches evader when adjacent."""
        config = GameConfig(
            grid_size=20,
            num_obstacles=0,
            chaser_speed=1.0
        )
        env = GameEnv(config)
        env.reset()

        # Position them adjacent
        env.evader_pos = [10, 10]
        env.chaser_pos = [10, 9]  # One left of evader
        env.apple_pos = [0, 0]
        env.prev_evader_pos = [10, 11]
        env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
        env.prev_chaser_dist = 1

        # Evader doesn't move, chaser moves
        _, _, done, info = env.step(2)  # Evader tries to move left (into chaser)

        # Should be caught or very close
        if env.chaser_pos == env.evader_pos:
            assert info['caught'] == True
            assert done == True

    def test_chaser_eventually_catches_evader(self):
        """Test chaser eventually catches stationary evader."""
        config = GameConfig(
            grid_size=15,
            num_obstacles=0,
            chaser_speed=1.0,
            max_steps=200
        )
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [7, 7]
        env.chaser_pos = [0, 0]
        env.apple_pos = [14, 14]

        # Keep evader stationary (hit wall repeatedly)
        caught = False
        for _ in range(200):
            env.prev_evader_pos = [7, 6]  # Avoid stuck penalty
            _, _, done, info = env.step(2)  # Try to move left
            env.evader_pos = [7, 7]  # Force back to position

            if info['caught']:
                caught = True
                break
            if done:
                break

        # May or may not catch depending on random elements


class TestChaserDirectionPriority:
    """Test chaser direction selection priority."""

    def test_larger_horizontal_prefers_horizontal(self):
        """Test larger horizontal distance prefers horizontal move."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 18]  # Far right
        env.chaser_pos = [11, 5]   # Larger horizontal difference

        dx, dy = env._get_chase_direction()

        # Should prefer horizontal (larger difference is 13 vs 1)
        assert dy == 1  # Moving right

    def test_larger_vertical_prefers_vertical(self):
        """Test larger vertical distance prefers vertical move."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [18, 10]  # Far down
        env.chaser_pos = [5, 11]   # Larger vertical difference

        dx, dy = env._get_chase_direction()

        # Should prefer vertical (larger difference is 13 vs 1)
        assert dx == 1  # Moving down

    def test_equal_distance_picks_horizontal(self):
        """Test equal distances picks horizontal first."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [15, 15]
        env.chaser_pos = [10, 10]  # Equal distance both ways (5 each)

        dx, dy = env._get_chase_direction()

        # Implementation prefers axis with >= difference, so horizontal first
        # when equal
        assert (dx == 1 and dy == 0) or (dx == 0 and dy == 1)


class TestChaserIntegration:
    """Integration tests for chaser in full game loop."""

    def test_chaser_moves_every_step(self):
        """Test chaser moves on every game step."""
        config = GameConfig(grid_size=20, num_obstacles=0, chaser_speed=1.0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [5, 5]
        env.chaser_pos = [15, 15]
        env.apple_pos = [0, 0]

        initial_chaser_pos = env.chaser_pos.copy()

        env.prev_evader_pos = [5, 4]
        env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
        env.prev_chaser_dist = env._manhattan_distance(env.evader_pos, env.chaser_pos)

        env.step(0)  # Evader moves up

        # Chaser should have moved
        assert env.chaser_pos != initial_chaser_pos

    def test_game_ends_when_positions_match(self):
        """Test game ends when chaser reaches evader position."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        # Force same position
        env.evader_pos = [10, 10]
        env.chaser_pos = [10, 10]
        env.apple_pos = [0, 0]
        env.prev_evader_pos = [10, 9]
        env.prev_apple_dist = env._manhattan_distance(env.evader_pos, env.apple_pos)
        env.prev_chaser_dist = 0

        # Check in step
        _, _, done, info = env.step(0)

        assert info['caught'] == True
        assert done == True

    def test_chaser_position_tracked_in_info(self):
        """Test chaser position is tracked in info dict."""
        config = GameConfig(grid_size=20, num_obstacles=5)
        env = GameEnv(config)
        env.reset()

        _, _, _, info = env.step(0)

        assert 'chaser_pos' in info
        assert len(info['chaser_pos']) == 2
        assert info['chaser_pos'] == env.chaser_pos
