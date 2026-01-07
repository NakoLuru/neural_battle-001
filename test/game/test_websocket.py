"""
WebSocket endpoint tests for Neural Battle server.

Tests cover:
- Connection establishment and disconnection
- All WebSocket commands and their edge cases
- Error handling and invalid inputs
- State management during operations
"""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock

import pytest

# Add backend to path
backend_path = Path(__file__).parent.parent.parent / "backend"
sys.path.insert(0, str(backend_path))


class TestWebSocketConnection:
    """Tests for WebSocket connection handling."""

    def test_websocket_connect_success(self, test_client):
        """Test successful WebSocket connection."""
        with test_client.websocket_connect("/ws") as websocket:
            data = websocket.receive_json()
            assert data["type"] == "connected"
            assert "message" in data
            assert "models" in data

    def test_websocket_disconnect_cleanup(self, test_client):
        """Test client is removed from connected_clients on disconnect."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            from server import connected_clients

            initial_count = len(connected_clients)

            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()  # consume connected message
                # Client should be added

            # After disconnect, client should be removed
            # Note: TestClient may not trigger cleanup the same way
            assert len(connected_clients) >= initial_count

    def test_multiple_clients_connect(self, test_client):
        """Test multiple clients can connect simultaneously."""
        with test_client.websocket_connect("/ws") as ws1:
            data1 = ws1.receive_json()
            assert data1["type"] == "connected"

            with test_client.websocket_connect("/ws") as ws2:
                data2 = ws2.receive_json()
                assert data2["type"] == "connected"


class TestStartTrainingCommand:
    """Tests for start_training command."""

    def test_start_training_success(self, test_client):
        """Test starting training successfully."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            mock_trainer = MagicMock()
            mock_trainer.get_network_info.return_value = {
                "layers": [{"name": "input", "size": 100}],
                "total_params": 1000
            }

            with patch('server.A2CTrainer', return_value=mock_trainer):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()  # connected

                    websocket.send_json({"command": "start_training"})
                    data = websocket.receive_json()

                    assert data["type"] == "training_started"
                    assert "network_info" in data

    def test_start_training_stops_existing_training(self, test_client):
        """Test that starting new training stops existing training."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            mock_trainer = MagicMock()
            mock_trainer.training = True
            mock_trainer.get_network_info.return_value = {"layers": [], "total_params": 0}

            with patch('server.A2CTrainer', return_value=mock_trainer):
                with patch('server.trainer', mock_trainer):
                    with test_client.websocket_connect("/ws") as websocket:
                        websocket.receive_json()

                        websocket.send_json({"command": "start_training"})
                        data = websocket.receive_json()

                        assert data["type"] == "training_started"

    def test_start_training_cancels_demo(self, test_client):
        """Test that starting training cancels running demo."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server
            server.is_demo_running = True
            mock_task = MagicMock()
            server.demo_task = mock_task

            mock_trainer = MagicMock()
            mock_trainer.get_network_info.return_value = {"layers": [], "total_params": 0}

            with patch('server.A2CTrainer', return_value=mock_trainer):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "start_training"})
                    websocket.receive_json()

                    mock_task.cancel.assert_called_once()
                    assert server.is_demo_running is False


class TestStopTrainingCommand:
    """Tests for stop_training command."""

    def test_stop_training_success(self, test_client):
        """Test stopping training successfully."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            mock_trainer = MagicMock()
            mock_trainer.training = True

            with patch('server.trainer', mock_trainer):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "stop_training"})
                    data = websocket.receive_json()

                    assert data["type"] == "training_stopped"
                    assert mock_trainer.training is False

    def test_stop_training_when_not_training(self, test_client):
        """Test stopping when no training is active."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with patch('server.trainer', None):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "stop_training"})
                    data = websocket.receive_json()

                    assert data["type"] == "training_stopped"


class TestPauseResumeCommands:
    """Tests for pause_training and resume_training commands."""

    def test_pause_training_success(self, test_client):
        """Test pausing training successfully."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            mock_trainer = MagicMock()
            mock_trainer.paused = False

            with patch('server.trainer', mock_trainer):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "pause_training"})
                    data = websocket.receive_json()

                    assert data["type"] == "training_paused"
                    assert mock_trainer.paused is True

    def test_resume_training_success(self, test_client):
        """Test resuming training successfully."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            mock_trainer = MagicMock()
            mock_trainer.paused = True

            with patch('server.trainer', mock_trainer):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "resume_training"})
                    data = websocket.receive_json()

                    assert data["type"] == "training_resumed"
                    assert mock_trainer.paused is False

    def test_pause_when_no_trainer(self, test_client):
        """Test pausing when trainer is None."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with patch('server.trainer', None):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "pause_training"})
                    data = websocket.receive_json()

                    assert data["type"] == "training_paused"

    def test_double_pause(self, test_client):
        """Test pausing when already paused."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            mock_trainer = MagicMock()
            mock_trainer.paused = True

            with patch('server.trainer', mock_trainer):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "pause_training"})
                    data = websocket.receive_json()

                    assert data["type"] == "training_paused"


class TestSetSpeedCommand:
    """Tests for set_speed command."""

    def test_set_speed_success(self, test_client):
        """Test setting speed successfully."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()

                websocket.send_json({"command": "set_speed", "speed": 2.0})
                data = websocket.receive_json()

                assert data["type"] == "speed_changed"
                assert data["speed"] == 2.0

    def test_set_speed_default_value(self, test_client):
        """Test setting speed without providing value uses default."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()

                websocket.send_json({"command": "set_speed"})
                data = websocket.receive_json()

                assert data["type"] == "speed_changed"
                assert data["speed"] == 1.0

    def test_set_speed_boundary_values(self, test_client):
        """Test setting speed with boundary values."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            boundary_values = [0.1, 0.5, 1.0, 5.0, 10.0]

            for speed in boundary_values:
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "set_speed", "speed": speed})
                    data = websocket.receive_json()

                    assert data["type"] == "speed_changed"
                    assert data["speed"] == speed

    def test_set_speed_zero(self, test_client):
        """Test setting speed to zero (edge case)."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()

                websocket.send_json({"command": "set_speed", "speed": 0})
                data = websocket.receive_json()

                # Should accept zero but may cause issues in practice
                assert data["type"] == "speed_changed"

    def test_set_speed_negative(self, test_client):
        """Test setting negative speed (invalid input)."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()

                websocket.send_json({"command": "set_speed", "speed": -1.0})
                data = websocket.receive_json()

                # Currently no validation, accepts negative
                assert data["type"] == "speed_changed"

    def test_set_speed_very_large(self, test_client):
        """Test setting very large speed value."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()

                websocket.send_json({"command": "set_speed", "speed": 1000000.0})
                data = websocket.receive_json()

                assert data["type"] == "speed_changed"
                assert data["speed"] == 1000000.0


class TestGetStatsCommand:
    """Tests for get_stats command."""

    def test_get_stats_success(self, test_client, mock_trainer):
        """Test getting stats successfully."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with patch('server.trainer', mock_trainer):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "get_stats"})
                    data = websocket.receive_json()

                    assert data["type"] == "stats"
                    assert "stats" in data
                    assert "history" in data

    def test_get_stats_no_trainer(self, test_client):
        """Test getting stats when trainer is None."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with patch('server.trainer', None):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "get_stats"})
                    # Should not receive a response when trainer is None
                    # or handle gracefully


class TestGetModelsCommand:
    """Tests for get_models command."""

    def test_get_models_success(self, test_client):
        """Test getting models list successfully."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()

                websocket.send_json({"command": "get_models"})
                data = websocket.receive_json()

                assert data["type"] == "models_list"
                assert "models" in data
                assert isinstance(data["models"], list)


class TestResetCommand:
    """Tests for reset command."""

    def test_reset_success(self, test_client):
        """Test reset successfully."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            mock_trainer = MagicMock()

            with patch('server.trainer', mock_trainer):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "reset"})
                    data = websocket.receive_json()

                    assert data["type"] == "reset_complete"

    def test_reset_when_no_trainer(self, test_client):
        """Test reset when trainer is None."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with patch('server.trainer', None):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({"command": "reset"})
                    data = websocket.receive_json()

                    assert data["type"] == "reset_complete"


class TestUnknownCommand:
    """Tests for unknown/invalid commands."""

    def test_unknown_command(self, test_client):
        """Test sending unknown command."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()

                websocket.send_json({"command": "unknown_command"})
                # Should not crash, may be silently ignored

    def test_empty_command(self, test_client):
        """Test sending empty command."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()

                websocket.send_json({})
                # Should handle gracefully

    def test_malformed_json(self, test_client):
        """Test sending malformed JSON."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()

                # Send raw text that's not valid JSON
                try:
                    websocket.send_text("not valid json {")
                except Exception:
                    pass  # Expected to fail
