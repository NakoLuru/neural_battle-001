"""
Chase-Evade Game Environment with Apple
- Evader (learning agent) tries to eat apples while avoiding chaser
- Chaser (rule-based AI) tries to catch evader
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, List, Optional
import random


@dataclass
class GameConfig:
    """Game configuration"""
    grid_size: int = 75  # 5x larger map
    num_obstacles: int = 80  # More obstacles for larger map
    num_apples: int = 10  # Number of apples on the map
    max_steps: int = 0  # 0 = unlimited
    chaser_speed: float = 0.8  # Probability chaser moves optimally
    apple_reward: float = 600.0  # Reward for eating apple
    caught_penalty: float = -100.0  # Penalty for being caught
    step_penalty: float = -0.1  # Small penalty per step to encourage efficiency
    wall_penalty: float = -5.0  # Base penalty for hitting wall/obstacle
    apple_near_chaser: bool = False  # If True, spawn apple near chaser; if False, spawn randomly
    # Distance shaping rewards
    apple_distance_coef: float = 0.5  # Reward for getting closer to apple
    chaser_distance_coef: float = 0.3  # Reward for getting farther from chaser
    # Consecutive penalty multipliers
    consecutive_wall_multiplier: float = 1.5  # Each consecutive wall hit adds this much more penalty
    consecutive_wall_max: int = 10  # Cap for consecutive wall hits
    stuck_penalty_sequence: tuple = (-1, -2, -3, -4, -6, -8, -10, -12)  # Penalty for each consecutive stuck
    stuck_end_penalty: float = -16.0  # Extra penalty when ending due to stuck (after sequence exhausted)
    valid_move_reward: float = 0.2  # Small reward for actually moving (encourages detours)


class GameEnv:
    """
    Grid-based chase-evade game with apple collection.

    State: full map view (positions of evader, chaser, apple, obstacles)
    Action: 0=up, 1=down, 2=left, 3=right
    Reward: +100 for apple, -100 if caught, -0.1 per step
    """

    # Action mappings
    ACTIONS = {
        0: (-1, 0),  # up
        1: (1, 0),   # down
        2: (0, -1),  # left
        3: (0, 1),   # right
    }

    def __init__(self, config: Optional[GameConfig] = None):
        self.config = config or GameConfig()
        self.grid_size = self.config.grid_size

        # Local view size (fixed regardless of map size)
        self.view_size = 31

        # Frame stacking for memory
        self.n_frames = 4
        self.frame_history = []

        # Single frame dimensions:
        # [6 positions] + [4 directions] + [2 distances] + [4 border distances] + [31x31 local view]
        self.single_frame_dim = 6 + 4 + 2 + 4 + self.view_size * self.view_size  # = 977

        # Total state with frame stacking
        self.state_dim = self.single_frame_dim * self.n_frames  # = 3908
        self.action_dim = 4

        self.reset()

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Reset environment and return initial state."""
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # Initialize grid (0=empty, 1=obstacle)
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int8)

        # Place obstacles randomly
        self._place_obstacles()

        # Place evader (learning agent) - start in a corner region
        self.evader_pos = self._find_empty_position(
            prefer_region=(0, self.grid_size // 3, 0, self.grid_size // 3)
        )

        # Place chaser (rule AI) - start in opposite corner
        self.chaser_pos = self._find_empty_position(
            prefer_region=(2 * self.grid_size // 3, self.grid_size,
                          2 * self.grid_size // 3, self.grid_size)
        )

        # Place multiple apples
        self.apple_positions = []
        for _ in range(self.config.num_apples):
            apple = self._spawn_apple()
            self.apple_positions.append(apple)

        # Keep apple_pos for backward compatibility (points to nearest apple)
        self.apple_pos = self._get_nearest_apple()

        self.steps = 0
        self.done = False
        self.caught = False
        self.apples_eaten = 0
        self.total_reward = 0.0

        # Tracking for shaping rewards (use nearest apple)
        self.prev_apple_dist = self._get_nearest_apple_distance()
        self.prev_chaser_dist = self._manhattan_distance(self.evader_pos, self.chaser_pos)
        self.prev_evader_pos = self.evader_pos.copy()
        self.consecutive_wall_hits = 0
        self.consecutive_stuck = 0

        # Initialize frame history with current frame
        initial_frame = self._get_single_frame()
        self.frame_history = [initial_frame.copy() for _ in range(self.n_frames)]

        return self._get_state()

    def _place_obstacles(self):
        """Place obstacles on the grid."""
        # Skip obstacle placement if grid is too small (need at least 3x3 for obstacles)
        if self.grid_size < 3:
            return

        placed = 0
        attempts = 0
        max_attempts = 1000

        while placed < self.config.num_obstacles and attempts < max_attempts:
            x = random.randint(1, self.grid_size - 2)
            y = random.randint(1, self.grid_size - 2)

            if self.grid[x, y] == 0:
                self.grid[x, y] = 1
                placed += 1
            attempts += 1

    def _find_empty_position(self, prefer_region: Optional[Tuple[int, int, int, int]] = None) -> List[int]:
        """Find an empty position on the grid."""
        attempts = 0
        max_attempts = 100

        while attempts < max_attempts:
            # Check if prefer_region is valid (has positive range)
            if prefer_region and prefer_region[1] > prefer_region[0] and prefer_region[3] > prefer_region[2]:
                x = random.randint(prefer_region[0], prefer_region[1] - 1)
                y = random.randint(prefer_region[2], prefer_region[3] - 1)
                x = max(0, min(x, self.grid_size - 1))
                y = max(0, min(y, self.grid_size - 1))
            else:
                x = random.randint(0, self.grid_size - 1)
                y = random.randint(0, self.grid_size - 1)

            if self.grid[x, y] == 0:
                return [x, y]
            attempts += 1

        # Fallback: find any empty position
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                if self.grid[x, y] == 0:
                    return [x, y]

        raise RuntimeError("No empty position found on grid")

    def _find_empty_position_excluding(self, exclude_positions: List[List[int]]) -> List[int]:
        """Find an empty position not in exclude list."""
        attempts = 0
        max_attempts = 200

        while attempts < max_attempts:
            x = random.randint(0, self.grid_size - 1)
            y = random.randint(0, self.grid_size - 1)

            if self.grid[x, y] == 0 and [x, y] not in exclude_positions:
                return [x, y]
            attempts += 1

        # Fallback
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                if self.grid[x, y] == 0 and [x, y] not in exclude_positions:
                    return [x, y]

        raise RuntimeError("No empty position found on grid")

    def _get_nearest_apple(self) -> List[int]:
        """Get the nearest apple position to evader (returns a copy)."""
        if not self.apple_positions:
            # Fallback to evader position (distance=0, neutral direction)
            # This is safer than [0,0] which might be an obstacle
            return self.evader_pos.copy()
        nearest = min(self.apple_positions,
                      key=lambda p: self._manhattan_distance(self.evader_pos, p))
        return nearest.copy()  # Return copy to avoid modifying original

    def _get_nearest_apple_distance(self) -> int:
        """Get distance to nearest apple."""
        if not self.apple_positions:
            return 0
        return min(self._manhattan_distance(self.evader_pos, p) for p in self.apple_positions)

    def _spawn_apple(self) -> List[int]:
        """Spawn apple based on config setting."""
        if self.config.apple_near_chaser:
            return self._spawn_apple_near_chaser()
        else:
            return self._spawn_apple_random()

    def _spawn_apple_random(self) -> List[int]:
        """Spawn apple at a random empty position."""
        # Exclude evader, chaser, and existing apples
        exclude = [self.evader_pos, self.chaser_pos]
        if hasattr(self, 'apple_positions'):
            exclude.extend(self.apple_positions)
        return self._find_empty_position_excluding(exclude)

    def _spawn_apple_near_chaser(self) -> List[int]:
        """Spawn apple near the chaser."""
        cx, cy = self.chaser_pos
        # Scale distance with grid size
        min_dist = max(3, self.grid_size // 5)  # ~15 for 75x75
        max_dist = max(5, self.grid_size // 3)  # ~25 for 75x75

        # Build exclusion list: evader, chaser, and existing apples
        exclude_positions = [self.evader_pos, self.chaser_pos]
        if hasattr(self, 'apple_positions'):
            exclude_positions.extend(self.apple_positions)

        candidates = []
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                if self.grid[x, y] == 0:  # Empty cell
                    dist = abs(x - cx) + abs(y - cy)  # Manhattan distance
                    if min_dist <= dist <= max_dist:
                        # Not on evader, chaser, or existing apples
                        if [x, y] not in exclude_positions:
                            candidates.append([x, y])

        if candidates:
            return random.choice(candidates)

        # Fallback: any empty position near chaser (also excluding existing apples)
        for dist in range(1, self.grid_size):
            for x in range(self.grid_size):
                for y in range(self.grid_size):
                    if self.grid[x, y] == 0:
                        if abs(x - cx) + abs(y - cy) <= dist:
                            if [x, y] not in exclude_positions:
                                return [x, y]

        # Ultimate fallback
        return self._find_empty_position_excluding(exclude_positions)

    def _get_single_frame(self) -> np.ndarray:
        """Get a single frame of state (without stacking)."""
        ex, ey = self.evader_pos
        cx, cy = self.chaser_pos

        # Use nearest apple for direction/distance features
        self.apple_pos = self._get_nearest_apple()
        ax, ay = self.apple_pos

        # Normalized positions
        norm_ex = ex / (self.grid_size - 1)
        norm_ey = ey / (self.grid_size - 1)
        norm_cx = cx / (self.grid_size - 1)
        norm_cy = cy / (self.grid_size - 1)
        norm_ax = ax / (self.grid_size - 1)
        norm_ay = ay / (self.grid_size - 1)

        # Direction vectors (normalized)
        chaser_dx = (cx - ex) / max(self.grid_size, 1)
        chaser_dy = (cy - ey) / max(self.grid_size, 1)
        apple_dx = (ax - ex) / max(self.grid_size, 1)
        apple_dy = (ay - ey) / max(self.grid_size, 1)

        # Distances (normalized)
        chaser_dist = (abs(cx - ex) + abs(cy - ey)) / (2 * self.grid_size)
        apple_dist = (abs(ax - ex) + abs(ay - ey)) / (2 * self.grid_size)

        # Border distances (normalized) - distance to each edge
        border_up = ex / (self.grid_size - 1)      # Distance to top
        border_down = (self.grid_size - 1 - ex) / (self.grid_size - 1)  # Distance to bottom
        border_left = ey / (self.grid_size - 1)    # Distance to left
        border_right = (self.grid_size - 1 - ey) / (self.grid_size - 1)  # Distance to right

        # Local view centered on evader (31x31)
        half = self.view_size // 2
        local_view = np.zeros((self.view_size, self.view_size), dtype=np.float32)

        for i in range(self.view_size):
            for j in range(self.view_size):
                gx = ex - half + i
                gy = ey - half + j
                if 0 <= gx < self.grid_size and 0 <= gy < self.grid_size:
                    # 0 = empty, 1 = obstacle
                    local_view[i, j] = self.grid[gx, gy]
                else:
                    # Out of bounds = wall
                    local_view[i, j] = 1

                # Mark chaser in local view
                if [gx, gy] == self.chaser_pos:
                    local_view[i, j] = 2  # Chaser
                # Mark all apples in local view
                elif [gx, gy] in self.apple_positions:
                    local_view[i, j] = 3  # Apple

        # Normalize local view
        local_view = local_view / 3.0

        frame = np.concatenate([
            [norm_ex, norm_ey, norm_cx, norm_cy, norm_ax, norm_ay],  # 6
            [chaser_dx, chaser_dy, apple_dx, apple_dy],              # 4
            [chaser_dist, apple_dist],                                # 2
            [border_up, border_down, border_left, border_right],     # 4
            local_view.flatten()                                      # 961
        ])

        return frame.astype(np.float32)

    def _get_state(self) -> np.ndarray:
        """Get stacked frames state (4 frames)."""
        # Stack all frames: oldest first, newest last
        state = np.concatenate(self.frame_history)
        return state.astype(np.float32)

    def _update_frame_history(self):
        """Update frame history with current frame."""
        current_frame = self._get_single_frame()
        self.frame_history.pop(0)  # Remove oldest
        self.frame_history.append(current_frame)  # Add newest

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Take a step in the environment.

        Returns: (next_state, reward, done, info)
        """
        if self.done:
            raise RuntimeError("Episode is done. Call reset().")

        if action not in self.ACTIONS:
            raise ValueError(f"Invalid action: {action}. Must be 0-3.")

        self.steps += 1
        reward = self.config.step_penalty  # Small penalty per step

        # Move evader
        valid_move = self._move_evader(action)

        # Check if evader moved into chaser's position (caught immediately)
        # This prevents the evader from "passing through" the chaser
        if self.evader_pos == self.chaser_pos:
            self.done = True
            self.caught = True
            reward += self.config.caught_penalty
            self.total_reward += reward
            self.prev_evader_pos = self.evader_pos.copy()
            info = {
                'steps': self.steps,
                'caught': self.caught,
                'evader_pos': self.evader_pos.copy(),
                'chaser_pos': self.chaser_pos.copy(),
                'apple_pos': self.apple_pos.copy(),
                'apples_eaten': self.apples_eaten,
                'ate_apple': False,
                'total_reward': self.total_reward,
                'consecutive_wall_hits': self.consecutive_wall_hits,
                'consecutive_stuck': self.consecutive_stuck,
            }
            self._update_frame_history()
            return self._get_state(), reward, self.done, info

        # Wall hit penalty with consecutive multiplier
        if not valid_move:
            self.consecutive_wall_hits = min(
                self.consecutive_wall_hits + 1,
                self.config.consecutive_wall_max
            )
            wall_penalty = self.config.wall_penalty * (
                1 + self.consecutive_wall_hits * self.config.consecutive_wall_multiplier
            )
            reward += wall_penalty
        else:
            self.consecutive_wall_hits = 0
            # Valid move reward - encourages finding paths around obstacles
            reward += self.config.valid_move_reward

        # Stuck penalty (staying in same position) - sequence based
        # Note: Only apply stuck penalty if the move was valid but position didn't change
        # (e.g., some external factor). Wall hits already have their own penalty.
        if self.evader_pos == self.prev_evader_pos:
            if valid_move:
                # Valid move but still in same position - this shouldn't happen normally
                # but could occur in future game mechanics
                self.consecutive_stuck += 1
                seq = self.config.stuck_penalty_sequence
                if self.consecutive_stuck <= len(seq):
                    reward += seq[self.consecutive_stuck - 1]
                else:
                    self.done = True
                    reward += self.config.stuck_end_penalty
            else:
                # Invalid move (wall hit) - already penalized, but track stuck count
                # for ending episode if stuck too long
                self.consecutive_stuck += 1
                if self.consecutive_stuck > len(self.config.stuck_penalty_sequence):
                    self.done = True
                    reward += self.config.stuck_end_penalty
        else:
            self.consecutive_stuck = 0

        # Check if ate any apple
        ate_apple = False
        eaten_apple_idx = None
        for idx, apple in enumerate(self.apple_positions):
            if self.evader_pos == apple:
                eaten_apple_idx = idx
                break

        if eaten_apple_idx is not None:
            reward += self.config.apple_reward
            self.apples_eaten += 1
            ate_apple = True
            # Remove eaten apple and spawn new one
            self.apple_positions.pop(eaten_apple_idx)
            new_apple = self._spawn_apple()
            self.apple_positions.append(new_apple)
            # Update nearest apple reference
            self.apple_pos = self._get_nearest_apple()
            # Reset apple distance tracking
            self.prev_apple_dist = self._get_nearest_apple_distance()
        else:
            # Distance shaping for apple (reward getting closer to nearest)
            curr_apple_dist = self._get_nearest_apple_distance()
            apple_dist_delta = self.prev_apple_dist - curr_apple_dist  # positive if closer
            reward += apple_dist_delta * self.config.apple_distance_coef
            self.prev_apple_dist = curr_apple_dist

        # Move chaser (rule-based AI)
        self._move_chaser()

        # Distance shaping for chaser (reward getting farther)
        curr_chaser_dist = self._manhattan_distance(self.evader_pos, self.chaser_pos)
        chaser_dist_delta = curr_chaser_dist - self.prev_chaser_dist  # positive if farther
        reward += chaser_dist_delta * self.config.chaser_distance_coef
        self.prev_chaser_dist = curr_chaser_dist

        # Check if caught
        if self.evader_pos == self.chaser_pos:
            self.done = True
            self.caught = True
            reward += self.config.caught_penalty

        # Check max steps (only if set)
        if self.config.max_steps > 0 and self.steps >= self.config.max_steps:
            self.done = True

        self.total_reward += reward

        # Update previous position for stuck detection
        self.prev_evader_pos = self.evader_pos.copy()

        info = {
            'steps': self.steps,
            'caught': self.caught,
            'evader_pos': self.evader_pos.copy(),
            'chaser_pos': self.chaser_pos.copy(),
            'apple_pos': self.apple_pos.copy(),
            'apples_eaten': self.apples_eaten,
            'ate_apple': ate_apple,
            'total_reward': self.total_reward,
            'consecutive_wall_hits': self.consecutive_wall_hits,
            'consecutive_stuck': self.consecutive_stuck,
        }

        # Update frame history for next state
        self._update_frame_history()

        return self._get_state(), reward, self.done, info

    def _move_evader(self, action: int) -> bool:
        """Move evader according to action. Returns True if move was valid."""
        dx, dy = self.ACTIONS[action]
        new_x = self.evader_pos[0] + dx
        new_y = self.evader_pos[1] + dy

        # Check boundaries and obstacles
        if (0 <= new_x < self.grid_size and
            0 <= new_y < self.grid_size and
            self.grid[new_x, new_y] == 0):
            self.evader_pos = [new_x, new_y]
            return True
        return False

    def _move_chaser(self):
        """Move chaser using rule-based AI."""
        # With some probability, move randomly (to make it less perfect)
        if random.random() > self.config.chaser_speed:
            # Random move
            action = random.randint(0, 3)
            dx, dy = self.ACTIONS[action]
        else:
            # Move towards evader (greedy)
            dx, dy = self._get_chase_direction()

        new_x = self.chaser_pos[0] + dx
        new_y = self.chaser_pos[1] + dy

        # Check boundaries and obstacles
        if (0 <= new_x < self.grid_size and
            0 <= new_y < self.grid_size and
            self.grid[new_x, new_y] == 0):
            self.chaser_pos = [new_x, new_y]

    def _get_chase_direction(self) -> Tuple[int, int]:
        """Get best direction to chase evader."""
        ex, ey = self.evader_pos
        cx, cy = self.chaser_pos

        dx = 0 if ex == cx else (1 if ex > cx else -1)
        dy = 0 if ey == cy else (1 if ey > cy else -1)

        # Prefer the axis with larger difference
        if abs(ex - cx) >= abs(ey - cy):
            # Try horizontal first (towards evader)
            if dx != 0 and self._can_move(cx + dx, cy):
                return (dx, 0)
            # Try vertical (towards evader)
            if dy != 0 and self._can_move(cx, cy + dy):
                return (0, dy)
            # Try opposite vertical (detour)
            if dy != 0 and self._can_move(cx, cy - dy):
                return (0, -dy)
            # Try opposite horizontal (detour)
            if dx != 0 and self._can_move(cx - dx, cy):
                return (-dx, 0)
        else:
            # Try vertical first (towards evader)
            if dy != 0 and self._can_move(cx, cy + dy):
                return (0, dy)
            # Try horizontal (towards evader)
            if dx != 0 and self._can_move(cx + dx, cy):
                return (dx, 0)
            # Try opposite horizontal (detour)
            if dx != 0 and self._can_move(cx - dx, cy):
                return (-dx, 0)
            # Try opposite vertical (detour)
            if dy != 0 and self._can_move(cx, cy - dy):
                return (0, -dy)

        # All 4 directions blocked, try any available direction
        for direction in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            if self._can_move(cx + direction[0], cy + direction[1]):
                return direction

        return (0, 0)  # Completely stuck

    def _can_move(self, x: int, y: int) -> bool:
        """Check if position is valid."""
        return (0 <= x < self.grid_size and
                0 <= y < self.grid_size and
                self.grid[x, y] == 0)

    def _manhattan_distance(self, pos1: List[int], pos2: List[int]) -> int:
        """Calculate Manhattan distance between two positions."""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def get_game_state(self) -> dict:
        """Get full game state for visualization."""
        return {
            'grid_size': self.grid_size,
            'obstacles': self.grid.tolist(),
            'evader_pos': self.evader_pos.copy(),
            'chaser_pos': self.chaser_pos.copy(),
            'apple_pos': self.apple_pos.copy() if self.apple_pos else None,  # Nearest apple (backward compat)
            'apple_positions': [pos.copy() for pos in self.apple_positions],  # All apples
            'steps': self.steps,
            'done': self.done,
            'caught': self.caught,
            'apples_eaten': self.apples_eaten,
            'total_reward': self.total_reward,
        }


if __name__ == "__main__":
    # Quick test
    env = GameEnv()
    state = env.reset()
    print(f"State shape: {state.shape}")
    print(f"State dim: {env.state_dim}")
    print(f"Action dim: {env.action_dim}")
    print(f"Apple position: {env.apple_pos}")

    # Run a few random steps
    total_reward = 0
    for i in range(200):
        action = random.randint(0, 3)
        state, reward, done, info = env.step(action)
        total_reward += reward
        if info['ate_apple']:
            print(f"Step {i}: Ate apple! Apples: {info['apples_eaten']}")
        if done:
            print(f"Episode ended. Steps: {info['steps']}, Caught: {info['caught']}, Apples: {info['apples_eaten']}")
            break

    print(f"Total reward: {total_reward:.2f}")
