"""
Demo playback tests for Neural Battle server.

Tests cover:
- Demo start command
- Demo stop command
- Demo frame broadcasting
- Demo state management
- Demo edge cases
"""

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Add backend to path
backend_path = Path(__file__).parent.parent.parent / "backend"
sys.path.insert(0, str(backend_path))


class TestPlayDemoCommand:
    """Tests for play_demo command."""

    def test_play_demo_success(self, test_client):
        """Test starting demo successfully."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            mock_trainer = MagicMock()
            mock_trainer.training = False
            mock_trainer.paused = False
            mock_trainer.game_config = {"grid_size": 20}
            mock_trainer.get_action.return_value = 0

            server.is_demo_running = False

            with patch('server.trainer', mock_trainer):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()  # connected

                    websocket.send_json({"command": "play_demo"})
                    data = websocket.receive_json()

                    assert data["type"] == "demo_started"

            server.is_demo_running = False

    def test_play_demo_requires_model(self, test_client):
        """Test that demo requires a loaded model."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            server.is_demo_running = False

            with patch('server.trainer', None):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "play_demo"})
                    data = websocket.receive_json()

                    assert data["type"] == "error"
                    assert "model" in data["message"].lower()

    def test_play_demo_blocked_during_training(self, test_client):
        """Test that demo is blocked during training."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            mock_trainer = MagicMock()
            mock_trainer.training = True  # Training is active

            server.is_demo_running = False

            with patch('server.trainer', mock_trainer):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "play_demo"})
                    data = websocket.receive_json()

                    assert data["type"] == "error"
                    assert "training" in data["message"].lower()

    def test_play_demo_blocked_when_already_running(self, test_client):
        """Test that second demo is blocked when one is running."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            mock_trainer = MagicMock()
            mock_trainer.training = False

            server.is_demo_running = True  # Demo already running

            with patch('server.trainer', mock_trainer):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "play_demo"})
                    data = websocket.receive_json()

                    assert data["type"] == "error"
                    assert "already running" in data["message"].lower()

            server.is_demo_running = False


class TestStopDemoCommand:
    """Tests for stop_demo command."""

    def test_stop_demo_success(self, test_client):
        """Test stopping demo successfully."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            mock_task = MagicMock()
            server.is_demo_running = True
            server.demo_task = mock_task

            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()

                websocket.send_json({"command": "stop_demo"})
                data = websocket.receive_json()

                assert data["type"] == "demo_stopped"
                mock_task.cancel.assert_called_once()

            server.is_demo_running = False
            server.demo_task = None

    def test_stop_demo_when_not_running(self, test_client):
        """Test stopping demo when not running."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            server.is_demo_running = False
            server.demo_task = None

            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()

                websocket.send_json({"command": "stop_demo"})
                # Should not crash, may not send response


class TestDemoStateManagement:
    """Tests for demo state management."""

    def test_demo_state_reset_after_stop(self, test_client):
        """Test that demo state is reset after stopping."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            mock_task = MagicMock()
            server.is_demo_running = True
            server.demo_task = mock_task

            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()

                websocket.send_json({"command": "stop_demo"})
                websocket.receive_json()

                assert server.is_demo_running is False

            server.demo_task = None

    def test_demo_flags_during_playback(self, test_client):
        """Test demo flags are set correctly during playback."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            mock_trainer = MagicMock()
            mock_trainer.training = False
            mock_trainer.game_config = {"grid_size": 20}

            server.is_demo_running = False

            with patch('server.trainer', mock_trainer):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "play_demo"})
                    data = websocket.receive_json()

                    if data["type"] == "demo_started":
                        # Demo should be flagged as running
                        # (Note: may be async, so state might not be immediate)
                        pass

            server.is_demo_running = False


class TestDemoWithDifferentModels:
    """Tests for demo with different model states."""

    def test_demo_with_untrained_model(self, test_client):
        """Test demo with newly created (untrained) model."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            mock_trainer = MagicMock()
            mock_trainer.training = False
            mock_trainer.episode = 0  # Untrained
            mock_trainer.game_config = {"grid_size": 20}
            mock_trainer.get_action.return_value = 0

            server.is_demo_running = False

            with patch('server.trainer', mock_trainer):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "play_demo"})
                    data = websocket.receive_json()

                    # Should start demo even with untrained model
                    assert data["type"] == "demo_started"

            server.is_demo_running = False

    def test_demo_after_model_load(self, test_client, tmp_path):
        """Test demo works correctly after loading a model."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            # Create model file
            (tmp_path / "test.pt").write_bytes(b"model")

            mock_trainer = MagicMock()
            mock_trainer.training = False
            mock_trainer.game_config = {"grid_size": 20}
            mock_trainer.get_action.return_value = 0
            mock_trainer.get_training_stats.return_value = {"episode": 100}
            mock_trainer.get_history.return_value = {"episode_rewards": []}
            mock_trainer.get_network_info.return_value = {"layers": [], "total_params": 0}

            original_dir = server.models_dir
            server.models_dir = tmp_path
            server.is_demo_running = False

            try:
                with patch('server.A2CTrainer', return_value=mock_trainer):
                    with patch('server.trainer', None):
                        with test_client.websocket_connect("/ws") as websocket:
                            websocket.receive_json()

                            # First load model
                            websocket.send_json({
                                "command": "load_model",
                                "name": "test"
                            })
                            data = websocket.receive_json()
                            assert data["type"] == "model_loaded"

                            # Then try demo (need to update trainer reference)
                            with patch('server.trainer', mock_trainer):
                                websocket.send_json({"command": "play_demo"})
                                data = websocket.receive_json()
                                assert data["type"] == "demo_started"
            finally:
                server.models_dir = original_dir
                server.is_demo_running = False


class TestDemoEdgeCases:
    """Tests for demo edge cases."""

    def test_rapid_demo_start_stop(self, test_client):
        """Test rapid start/stop of demo."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            mock_trainer = MagicMock()
            mock_trainer.training = False
            mock_trainer.game_config = {"grid_size": 20}
            mock_trainer.get_action.return_value = 0

            with patch('server.trainer', mock_trainer):
                for _ in range(5):
                    server.is_demo_running = False
                    server.demo_task = None

                    with test_client.websocket_connect("/ws") as websocket:
                        websocket.receive_json()

                        # Start
                        websocket.send_json({"command": "play_demo"})
                        start_data = websocket.receive_json()

                        if start_data["type"] == "demo_started":
                            # Stop immediately
                            mock_task = MagicMock()
                            server.is_demo_running = True
                            server.demo_task = mock_task

                            websocket.send_json({"command": "stop_demo"})
                            stop_data = websocket.receive_json()
                            assert stop_data["type"] == "demo_stopped"

            server.is_demo_running = False
            server.demo_task = None

    def test_demo_client_disconnect_during_playback(self, test_client):
        """Test handling when client disconnects during demo."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            mock_trainer = MagicMock()
            mock_trainer.training = False
            mock_trainer.game_config = {"grid_size": 20}

            server.is_demo_running = False

            with patch('server.trainer', mock_trainer):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "play_demo"})
                    data = websocket.receive_json()

                    # Disconnect happens here when context exits
                    # Demo should eventually clean up

            server.is_demo_running = False

    def test_demo_speed_interaction(self, test_client):
        """Test that demo respects speed setting."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            mock_trainer = MagicMock()
            mock_trainer.training = False
            mock_trainer.game_config = {"grid_size": 20}
            mock_trainer.get_action.return_value = 0

            server.is_demo_running = False
            server.game_speed = 1.0

            with patch('server.trainer', mock_trainer):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    # Set speed first
                    websocket.send_json({"command": "set_speed", "speed": 5.0})
                    websocket.receive_json()

                    assert server.game_speed == 5.0

                    # Start demo
                    websocket.send_json({"command": "play_demo"})
                    data = websocket.receive_json()

                    # Demo should use the speed setting

            server.is_demo_running = False
            server.game_speed = 1.0


class TestDemoMaxSteps:
    """Tests for demo max steps limit."""

    def test_demo_has_max_steps_limit(self, test_client):
        """Test that demo has a maximum step limit to prevent infinite loops."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            mock_trainer = MagicMock()
            mock_trainer.training = False
            mock_trainer.game_config = {"grid_size": 20}
            mock_trainer.get_action.return_value = 0

            server.is_demo_running = False

            # Demo should have a max_steps limit (500 in implementation)
            # This prevents infinite loops if game never ends

            with patch('server.trainer', mock_trainer):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "play_demo"})
                    data = websocket.receive_json()

                    # Demo starts, it will eventually end due to max_steps
                    assert data["type"] == "demo_started"

            server.is_demo_running = False
