"""
Pytest configuration and shared fixtures for web tests.
"""

import asyncio
import sys
from pathlib import Path
from typing import AsyncGenerator, Generator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from httpx import AsyncClient, ASGITransport

# Add backend to path
backend_path = Path(__file__).parent.parent.parent / "backend"
sys.path.insert(0, str(backend_path))


@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    """Create event loop for async tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def mock_trainer():
    """Create a mock A2CTrainer instance."""
    trainer = MagicMock()
    trainer.training = False
    trainer.paused = False
    trainer.episode = 10
    trainer.game_config = {"grid_size": 20}
    trainer.get_network_info.return_value = {
        "layers": [
            {"name": "input", "size": 100},
            {"name": "hidden", "size": 64},
            {"name": "output", "size": 4},
        ],
        "total_params": 10000,
    }
    trainer.get_training_stats.return_value = {
        "episode": 10,
        "avg_reward": 50.0,
        "avg_length": 100,
        "total_steps": 1000,
        "avg_entropy": 0.5,
        "avg_apples": 2.0,
    }
    trainer.get_history.return_value = {
        "episode_rewards": [10, 20, 30, 40, 50],
        "apples_per_episode": [1, 1, 2, 2, 3],
    }
    trainer.train_step.return_value = {
        "episode": 11,
        "reward": 55.0,
        "length": 110,
        "final_game_state": {
            "grid_size": 20,
            "evader_pos": [5, 5],
            "chaser_pos": [10, 10],
            "apple_pos": [15, 15],
            "obstacles": [[0] * 20 for _ in range(20)],
        },
    }
    trainer.get_action.return_value = 0
    return trainer


@pytest.fixture
def mock_game_env():
    """Create a mock GameEnv instance."""
    env = MagicMock()
    env.done = False
    env.caught = False
    env.steps = 0
    env.evader_pos = [5, 5]
    env.chaser_pos = [10, 10]
    env.reset.return_value = [0.0] * 100
    env.step.return_value = ([0.0] * 100, 1.0, False, {})
    env.get_game_state.return_value = {
        "grid_size": 20,
        "evader_pos": [5, 5],
        "chaser_pos": [10, 10],
        "apple_pos": [15, 15],
        "obstacles": [[0] * 20 for _ in range(20)],
        "apples_eaten": 0,
    }
    return env


@pytest.fixture
def app():
    """Create FastAPI app with mocked dependencies."""
    with patch.dict(sys.modules, {
        'game_env': MagicMock(),
        'a2c_trainer': MagicMock(),
    }):
        # Import server after mocking
        import importlib
        if 'server' in sys.modules:
            importlib.reload(sys.modules['server'])
        from server import app as fastapi_app
        yield fastapi_app


@pytest.fixture
def test_client(app):
    """Create synchronous test client."""
    return TestClient(app)


@pytest.fixture
async def async_client(app) -> AsyncGenerator[AsyncClient, None]:
    """Create async test client."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.fixture
def reset_server_state():
    """Reset global server state before each test."""
    def _reset():
        try:
            from server import connected_clients
            connected_clients.clear()
        except ImportError:
            pass

        # Reset global variables
        import server
        server.trainer = None
        server.training_task = None
        server.demo_task = None
        server.is_demo_running = False
        server.game_speed = 1.0

    _reset()
    yield
    _reset()


@pytest.fixture
def temp_models_dir(tmp_path):
    """Create temporary models directory."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    return models_dir


@pytest.fixture
def sample_model_file(temp_models_dir):
    """Create a sample model file."""
    model_path = temp_models_dir / "test_model.pt"
    model_path.write_bytes(b"fake model data")
    return model_path
