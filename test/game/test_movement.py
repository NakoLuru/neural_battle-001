"""
Movement and collision tests - testing evader movement and boundary handling.
"""
import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'backend'))

from game_env import GameEnv, GameConfig


class TestEvaderMovement:
    """Test evader movement mechanics."""

    def test_move_up(self):
        """Test moving up (action 0)."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 10]
        env.chaser_pos = [0, 0]
        env.apple_pos = [15, 15]

        result = env._move_evader(0)

        assert result == True
        assert env.evader_pos == [9, 10]

    def test_move_down(self):
        """Test moving down (action 1)."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 10]
        env.chaser_pos = [0, 0]
        env.apple_pos = [15, 15]

        result = env._move_evader(1)

        assert result == True
        assert env.evader_pos == [11, 10]

    def test_move_left(self):
        """Test moving left (action 2)."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 10]
        env.chaser_pos = [0, 0]
        env.apple_pos = [15, 15]

        result = env._move_evader(2)

        assert result == True
        assert env.evader_pos == [10, 9]

    def test_move_right(self):
        """Test moving right (action 3)."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 10]
        env.chaser_pos = [0, 0]
        env.apple_pos = [15, 15]

        result = env._move_evader(3)

        assert result == True
        assert env.evader_pos == [10, 11]

    def test_action_mapping_correct(self):
        """Test action to direction mapping is correct."""
        env = GameEnv()
        assert env.ACTIONS[0] == (-1, 0)  # up
        assert env.ACTIONS[1] == (1, 0)   # down
        assert env.ACTIONS[2] == (0, -1)  # left
        assert env.ACTIONS[3] == (0, 1)   # right


class TestBoundaryCollisions:
    """Test boundary collision handling."""

    def test_move_blocked_at_top_boundary(self):
        """Test movement blocked at top boundary."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [0, 10]  # Top edge

        result = env._move_evader(0)  # Try to move up

        assert result == False
        assert env.evader_pos == [0, 10]  # Position unchanged

    def test_move_blocked_at_bottom_boundary(self):
        """Test movement blocked at bottom boundary."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [19, 10]  # Bottom edge

        result = env._move_evader(1)  # Try to move down

        assert result == False
        assert env.evader_pos == [19, 10]

    def test_move_blocked_at_left_boundary(self):
        """Test movement blocked at left boundary."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 0]  # Left edge

        result = env._move_evader(2)  # Try to move left

        assert result == False
        assert env.evader_pos == [10, 0]

    def test_move_blocked_at_right_boundary(self):
        """Test movement blocked at right boundary."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 19]  # Right edge

        result = env._move_evader(3)  # Try to move right

        assert result == False
        assert env.evader_pos == [10, 19]

    def test_corner_top_left(self):
        """Test movement at top-left corner."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [0, 0]

        # Up and left should be blocked
        assert env._move_evader(0) == False  # up
        env.evader_pos = [0, 0]
        assert env._move_evader(2) == False  # left

        # Down and right should work
        env.evader_pos = [0, 0]
        assert env._move_evader(1) == True  # down
        env.evader_pos = [0, 0]
        assert env._move_evader(3) == True  # right

    def test_corner_top_right(self):
        """Test movement at top-right corner."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [0, 19]

        assert env._move_evader(0) == False  # up
        env.evader_pos = [0, 19]
        assert env._move_evader(3) == False  # right
        env.evader_pos = [0, 19]
        assert env._move_evader(1) == True  # down
        env.evader_pos = [0, 19]
        assert env._move_evader(2) == True  # left

    def test_corner_bottom_left(self):
        """Test movement at bottom-left corner."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [19, 0]

        assert env._move_evader(1) == False  # down
        env.evader_pos = [19, 0]
        assert env._move_evader(2) == False  # left
        env.evader_pos = [19, 0]
        assert env._move_evader(0) == True  # up
        env.evader_pos = [19, 0]
        assert env._move_evader(3) == True  # right

    def test_corner_bottom_right(self):
        """Test movement at bottom-right corner."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [19, 19]

        assert env._move_evader(1) == False  # down
        env.evader_pos = [19, 19]
        assert env._move_evader(3) == False  # right
        env.evader_pos = [19, 19]
        assert env._move_evader(0) == True  # up
        env.evader_pos = [19, 19]
        assert env._move_evader(2) == True  # left


class TestObstacleCollisions:
    """Test obstacle collision handling."""

    def test_move_blocked_by_obstacle(self):
        """Test movement blocked by obstacle."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 10]
        env.grid[10, 11] = 1  # Obstacle to the right

        result = env._move_evader(3)  # Try to move right

        assert result == False
        assert env.evader_pos == [10, 10]

    def test_can_move_around_obstacle(self):
        """Test can move around obstacles."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 10]
        env.grid[10, 11] = 1  # Obstacle to the right

        # Can still move up
        assert env._move_evader(0) == True
        env.evader_pos = [10, 10]

        # Can still move down
        assert env._move_evader(1) == True
        env.evader_pos = [10, 10]

        # Can still move left
        assert env._move_evader(2) == True

    def test_surrounded_by_obstacles(self):
        """Test movement when surrounded by obstacles."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 10]
        env.grid[9, 10] = 1   # up
        env.grid[11, 10] = 1  # down
        env.grid[10, 9] = 1   # left
        env.grid[10, 11] = 1  # right

        # All moves should be blocked
        for action in range(4):
            env.evader_pos = [10, 10]
            result = env._move_evader(action)
            assert result == False


class TestObstaclePlacement:
    """Test obstacle placement mechanics."""

    def test_obstacles_placed_on_grid(self):
        """Test obstacles are placed on grid."""
        config = GameConfig(grid_size=30, num_obstacles=50)
        env = GameEnv(config)
        env.reset()

        obstacle_count = (env.grid == 1).sum()
        assert obstacle_count > 0
        assert obstacle_count <= config.num_obstacles

    def test_obstacles_not_at_edges(self):
        """Test obstacles not placed at grid edges."""
        config = GameConfig(grid_size=30, num_obstacles=100)
        env = GameEnv(config)
        env.reset()

        # Check edges have no obstacles (obstacles placed from 1 to size-2)
        # Top and bottom rows
        assert env.grid[0, :].sum() == 0
        assert env.grid[-1, :].sum() == 0
        # Left and right columns
        assert env.grid[:, 0].sum() == 0
        assert env.grid[:, -1].sum() == 0

    def test_many_obstacles_still_has_empty_positions(self):
        """Test with many obstacles, still can find empty positions."""
        config = GameConfig(grid_size=20, num_obstacles=200)
        env = GameEnv(config)

        # Should not raise error
        state = env.reset()
        assert state is not None
        assert env.evader_pos is not None
        assert env.chaser_pos is not None
        assert env.apple_pos is not None


class TestPositionFinding:
    """Test empty position finding mechanics."""

    def test_find_empty_position_basic(self):
        """Test finding empty position on basic grid."""
        config = GameConfig(grid_size=20, num_obstacles=10)
        env = GameEnv(config)
        env.reset()

        pos = env._find_empty_position()
        assert env.grid[pos[0], pos[1]] == 0

    def test_find_empty_position_with_region(self):
        """Test finding empty position in preferred region."""
        config = GameConfig(grid_size=30, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        # Find position in top-left quadrant
        pos = env._find_empty_position(prefer_region=(0, 10, 0, 10))
        assert 0 <= pos[0] < 10
        assert 0 <= pos[1] < 10

    def test_find_empty_position_excluding(self):
        """Test finding empty position excluding certain positions."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        exclude = [[5, 5], [10, 10], [15, 15]]
        pos = env._find_empty_position_excluding(exclude)

        assert pos not in exclude
        assert env.grid[pos[0], pos[1]] == 0

    def test_find_empty_position_fallback(self):
        """Test fallback when preferred region is full."""
        config = GameConfig(grid_size=10, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        # Fill small region with obstacles
        for x in range(3):
            for y in range(3):
                env.grid[x, y] = 1

        # Should fall back to any empty position
        pos = env._find_empty_position(prefer_region=(0, 3, 0, 3))
        assert env.grid[pos[0], pos[1]] == 0


class TestAppleSpawning:
    """Test apple spawning mechanics."""

    def test_apple_spawns_random(self):
        """Test apple spawns at random position."""
        config = GameConfig(grid_size=20, num_obstacles=5, apple_near_chaser=False)
        env = GameEnv(config)
        env.reset()

        # Apple should not be on evader or chaser
        assert env.apple_pos != env.evader_pos
        assert env.apple_pos != env.chaser_pos

    def test_apple_spawns_near_chaser(self):
        """Test apple spawns near chaser when configured."""
        config = GameConfig(grid_size=30, num_obstacles=5, apple_near_chaser=True)
        env = GameEnv(config)
        env.reset()

        chaser_dist = env._manhattan_distance(env.apple_pos, env.chaser_pos)
        # Should be within reasonable distance of chaser
        assert chaser_dist <= config.grid_size // 3 + 5

    def test_apple_not_on_obstacle(self):
        """Test apple doesn't spawn on obstacle."""
        config = GameConfig(grid_size=20, num_obstacles=50)
        env = GameEnv(config)
        env.reset()

        ax, ay = env.apple_pos
        assert env.grid[ax, ay] == 0

    def test_apple_respawn_not_on_evader(self):
        """Test respawned apple not on evader position."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        # Move evader to current apple position
        env.evader_pos = env.apple_pos.copy()

        # Respawn apple
        new_apple = env._spawn_apple()

        assert new_apple != env.evader_pos


class TestLocalView:
    """Test local view (observation) generation."""

    def test_local_view_size(self):
        """Test local view has correct size."""
        env = GameEnv()
        env.reset()
        frame = env._get_single_frame()

        # Local view is 31x31 = 961, plus other features
        assert env.view_size == 31

    def test_local_view_boundary_handling(self):
        """Test local view handles boundary correctly."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        # Place evader at corner
        env.evader_pos = [0, 0]
        frame = env._get_single_frame()

        # Frame should still be valid (out of bounds = wall)
        assert frame is not None
        assert len(frame) == env.single_frame_dim

    def test_local_view_shows_chaser(self):
        """Test local view marks chaser position."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 10]
        env.chaser_pos = [10, 12]  # 2 cells to the right, within view

        frame = env._get_single_frame()
        # The local view starts at index 16 (after positions, directions, distances, borders)
        local_view_start = 6 + 4 + 2 + 4
        local_view = frame[local_view_start:].reshape(31, 31)

        # Chaser should be marked (value 2/3.0 after normalization)
        center = 15  # Evader at center of 31x31 view
        # Chaser is at (10, 12), evader at (10, 10), so relative (0, 2)
        chaser_in_view_x = center + 0
        chaser_in_view_y = center + 2
        assert local_view[chaser_in_view_x, chaser_in_view_y] == 2.0 / 3.0

    def test_local_view_shows_apple(self):
        """Test local view marks apple position."""
        config = GameConfig(grid_size=20, num_obstacles=0)
        env = GameEnv(config)
        env.reset()

        env.evader_pos = [10, 10]
        env.apple_pos = [8, 10]  # 2 cells up
        env.chaser_pos = [0, 0]  # Far away

        frame = env._get_single_frame()
        local_view_start = 6 + 4 + 2 + 4
        local_view = frame[local_view_start:].reshape(31, 31)

        center = 15
        # Apple is at (8, 10), evader at (10, 10), so relative (-2, 0)
        apple_in_view_x = center - 2
        apple_in_view_y = center + 0
        assert local_view[apple_in_view_x, apple_in_view_y] == 3.0 / 3.0


class TestEntityInitialPositions:
    """Test initial entity positioning."""

    def test_evader_starts_in_corner_region(self):
        """Test evader starts in designated corner region."""
        config = GameConfig(grid_size=30, num_obstacles=5)
        env = GameEnv(config)
        env.reset(seed=42)

        ex, ey = env.evader_pos
        # Should be in top-left region (0 to grid_size/3)
        assert ex < config.grid_size // 3 + 5  # Some tolerance
        assert ey < config.grid_size // 3 + 5

    def test_chaser_starts_opposite_corner(self):
        """Test chaser starts in opposite corner from evader."""
        config = GameConfig(grid_size=30, num_obstacles=5)
        env = GameEnv(config)
        env.reset(seed=42)

        cx, cy = env.chaser_pos
        # Should be in bottom-right region
        assert cx > 2 * config.grid_size // 3 - 5
        assert cy > 2 * config.grid_size // 3 - 5

    def test_entities_not_overlapping(self):
        """Test entities don't overlap at start."""
        config = GameConfig(grid_size=20, num_obstacles=10)
        env = GameEnv(config)

        for seed in range(10):
            env.reset(seed=seed)
            assert env.evader_pos != env.chaser_pos
            assert env.evader_pos != env.apple_pos
            assert env.chaser_pos != env.apple_pos
