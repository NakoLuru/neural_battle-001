"""
Vectorized Environment for Parallel Training
Manages multiple game environments running in parallel using multiprocessing
"""

import numpy as np
from multiprocessing import Process, Pipe
from typing import List, Tuple, Optional, Callable
from game_env import GameEnv, GameConfig


def worker_process(remote, parent_remote, env_fn):
    """
    Worker process that runs a single environment.
    Communicates with main process via Pipe.
    """
    parent_remote.close()
    env = env_fn()

    while True:
        try:
            cmd, data = remote.recv()

            if cmd == 'step':
                state, reward, done, info = env.step(data)
                if done:
                    # Auto-reset and return new initial state
                    info['terminal_state'] = state
                    info['terminal_observation'] = True
                    state = env.reset()
                remote.send((state, reward, done, info))

            elif cmd == 'reset':
                state = env.reset()
                remote.send(state)

            elif cmd == 'get_game_state':
                remote.send(env.get_game_state())

            elif cmd == 'get_spaces':
                remote.send((env.state_dim, env.action_dim))

            elif cmd == 'close':
                remote.close()
                break

            else:
                raise ValueError(f"Unknown command: {cmd}")

        except EOFError:
            break


class VectorizedGameEnv:
    """
    Vectorized environment that runs multiple GameEnv instances in parallel.

    Uses multiprocessing for true parallelism, bypassing Python's GIL.
    """

    def __init__(
        self,
        num_envs: int,
        game_config: Optional[GameConfig] = None,
    ):
        """
        Args:
            num_envs: Number of parallel environments
            game_config: Configuration for each environment
        """
        self.num_envs = num_envs
        self.game_config = game_config or GameConfig()

        # Create environment factory function
        def make_env():
            return GameEnv(self.game_config)

        # Get dimensions from a temporary env
        temp_env = make_env()
        self.state_dim = temp_env.state_dim
        self.action_dim = temp_env.action_dim
        del temp_env

        # Create pipes for communication
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(num_envs)])

        # Create and start worker processes
        self.processes = []
        for work_remote, remote in zip(self.work_remotes, self.remotes):
            process = Process(
                target=worker_process,
                args=(work_remote, remote, make_env),
                daemon=True
            )
            process.start()
            self.processes.append(process)
            work_remote.close()  # Close in parent process

        self.closed = False

    def reset(self) -> np.ndarray:
        """
        Reset all environments.

        Returns:
            states: Array of shape (num_envs, state_dim)
        """
        for remote in self.remotes:
            remote.send(('reset', None))

        states = [remote.recv() for remote in self.remotes]
        return np.stack(states)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        """
        Take a step in all environments.

        Args:
            actions: Array of shape (num_envs,) with action for each env

        Returns:
            states: Array of shape (num_envs, state_dim)
            rewards: Array of shape (num_envs,)
            dones: Array of shape (num_envs,)
            infos: List of info dicts
        """
        # Send actions to all workers
        for remote, action in zip(self.remotes, actions):
            remote.send(('step', int(action)))

        # Collect results
        results = [remote.recv() for remote in self.remotes]
        states, rewards, dones, infos = zip(*results)

        return (
            np.stack(states),
            np.array(rewards, dtype=np.float32),
            np.array(dones, dtype=np.bool_),
            list(infos)
        )

    def get_game_states(self) -> List[dict]:
        """Get game states from all environments for visualization."""
        for remote in self.remotes:
            remote.send(('get_game_state', None))
        return [remote.recv() for remote in self.remotes]

    def close(self):
        """Close all environments and worker processes."""
        if self.closed:
            return

        for remote in self.remotes:
            try:
                remote.send(('close', None))
            except BrokenPipeError:
                pass

        for process in self.processes:
            process.join(timeout=1)
            if process.is_alive():
                process.terminate()

        self.closed = True

    def __del__(self):
        self.close()


class SyncVectorizedGameEnv:
    """
    Synchronous vectorized environment (no multiprocessing).
    Simpler but limited by Python's GIL.
    Useful for debugging or when num_envs is small.
    """

    def __init__(
        self,
        num_envs: int,
        game_config: Optional[GameConfig] = None,
    ):
        self.num_envs = num_envs
        self.game_config = game_config or GameConfig()

        # Create environments
        self.envs = [GameEnv(self.game_config) for _ in range(num_envs)]

        self.state_dim = self.envs[0].state_dim
        self.action_dim = self.envs[0].action_dim

    def reset(self) -> np.ndarray:
        """Reset all environments."""
        states = [env.reset() for env in self.envs]
        return np.stack(states)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        """Take a step in all environments."""
        states = []
        rewards = []
        dones = []
        infos = []

        for env, action in zip(self.envs, actions):
            state, reward, done, info = env.step(int(action))

            if done:
                info['terminal_state'] = state
                info['terminal_observation'] = True
                state = env.reset()

            states.append(state)
            rewards.append(reward)
            dones.append(done)
            infos.append(info)

        return (
            np.stack(states),
            np.array(rewards, dtype=np.float32),
            np.array(dones, dtype=np.bool_),
            infos
        )

    def get_game_states(self) -> List[dict]:
        """Get game states from all environments."""
        return [env.get_game_state() for env in self.envs]

    def close(self):
        """Close all environments."""
        pass


if __name__ == "__main__":
    # Quick test
    import time

    num_envs = 64
    num_steps = 1000

    print(f"Testing with {num_envs} environments, {num_steps} steps each")
    print()

    # Test multiprocessing version
    print("Testing VectorizedGameEnv (multiprocessing)...")
    vec_env = VectorizedGameEnv(num_envs)

    start = time.time()
    states = vec_env.reset()
    print(f"States shape: {states.shape}")

    total_rewards = np.zeros(num_envs)
    for i in range(num_steps):
        actions = np.random.randint(0, 4, size=num_envs)
        states, rewards, dones, infos = vec_env.step(actions)
        total_rewards += rewards

    elapsed = time.time() - start
    total_steps = num_envs * num_steps
    print(f"Time: {elapsed:.2f}s")
    print(f"Steps/sec: {total_steps / elapsed:.0f}")
    print(f"Avg reward: {total_rewards.mean():.2f}")

    vec_env.close()
    print()

    # Test sync version for comparison
    print("Testing SyncVectorizedGameEnv (no multiprocessing)...")
    sync_env = SyncVectorizedGameEnv(num_envs)

    start = time.time()
    states = sync_env.reset()

    total_rewards = np.zeros(num_envs)
    for i in range(num_steps):
        actions = np.random.randint(0, 4, size=num_envs)
        states, rewards, dones, infos = sync_env.step(actions)
        total_rewards += rewards

    elapsed = time.time() - start
    print(f"Time: {elapsed:.2f}s")
    print(f"Steps/sec: {total_steps / elapsed:.0f}")
    print(f"Avg reward: {total_rewards.mean():.2f}")

    sync_env.close()
