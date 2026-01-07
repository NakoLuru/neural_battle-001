"""
Model management tests for Neural Battle server.

Tests cover:
- Save model command
- Load model command
- Model file handling
- Error conditions
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add backend to path
backend_path = Path(__file__).parent.parent.parent / "backend"
sys.path.insert(0, str(backend_path))


class TestSaveModelCommand:
    """Tests for save_model command."""

    def test_save_model_success(self, test_client, tmp_path):
        """Test saving model successfully."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            mock_trainer = MagicMock()
            mock_trainer.episode = 100

            original_dir = server.models_dir
            server.models_dir = tmp_path

            try:
                with patch('server.trainer', mock_trainer):
                    with test_client.websocket_connect("/ws") as websocket:
                        websocket.receive_json()

                        websocket.send_json({
                            "command": "save_model",
                            "name": "test_model"
                        })
                        data = websocket.receive_json()

                        assert data["type"] == "model_saved"
                        assert data["name"] == "test_model"
                        mock_trainer.save_model.assert_called_once()
            finally:
                server.models_dir = original_dir

    def test_save_model_default_name(self, test_client, tmp_path):
        """Test saving model with default name."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            mock_trainer = MagicMock()
            mock_trainer.episode = 50

            original_dir = server.models_dir
            server.models_dir = tmp_path

            try:
                with patch('server.trainer', mock_trainer):
                    with test_client.websocket_connect("/ws") as websocket:
                        websocket.receive_json()

                        websocket.send_json({"command": "save_model"})
                        data = websocket.receive_json()

                        assert data["type"] == "model_saved"
                        assert "model_50" in data["name"]
            finally:
                server.models_dir = original_dir

    def test_save_model_no_trainer(self, test_client):
        """Test saving model when trainer is None."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with patch('server.trainer', None):
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({
                        "command": "save_model",
                        "name": "test"
                    })
                    # Should not crash, may not send response

    def test_save_model_special_characters(self, test_client, tmp_path):
        """Test saving model with special characters in name."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            mock_trainer = MagicMock()
            mock_trainer.episode = 10

            original_dir = server.models_dir
            server.models_dir = tmp_path

            try:
                with patch('server.trainer', mock_trainer):
                    with test_client.websocket_connect("/ws") as websocket:
                        websocket.receive_json()

                        # Test various special characters
                        special_names = [
                            "model-v1",
                            "model_v2",
                            "model.v3",
                            "model 2024",  # Space
                        ]

                        for name in special_names:
                            websocket.send_json({
                                "command": "save_model",
                                "name": name
                            })
                            data = websocket.receive_json()
                            assert data["type"] == "model_saved"
            finally:
                server.models_dir = original_dir

    def test_save_model_overwrite(self, test_client, tmp_path):
        """Test overwriting existing model."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            mock_trainer = MagicMock()
            mock_trainer.episode = 10

            original_dir = server.models_dir
            server.models_dir = tmp_path

            # Create existing model
            (tmp_path / "existing.pt").write_bytes(b"old model")

            try:
                with patch('server.trainer', mock_trainer):
                    with test_client.websocket_connect("/ws") as websocket:
                        websocket.receive_json()

                        websocket.send_json({
                            "command": "save_model",
                            "name": "existing"
                        })
                        data = websocket.receive_json()

                        # Should succeed (overwrite)
                        assert data["type"] == "model_saved"
            finally:
                server.models_dir = original_dir


class TestLoadModelCommand:
    """Tests for load_model command."""

    def test_load_model_success(self, test_client, tmp_path):
        """Test loading model successfully."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            # Create model file
            (tmp_path / "test_model.pt").write_bytes(b"model data")

            mock_trainer = MagicMock()
            mock_trainer.get_training_stats.return_value = {
                "episode": 100,
                "avg_reward": 50.0,
                "avg_length": 100,
                "total_steps": 10000,
                "avg_entropy": 0.5,
                "avg_apples": 2.0,
            }
            mock_trainer.get_history.return_value = {
                "episode_rewards": [10, 20, 30],
                "apples_per_episode": [1, 2, 3],
            }
            mock_trainer.get_network_info.return_value = {
                "layers": [],
                "total_params": 1000
            }

            original_dir = server.models_dir
            server.models_dir = tmp_path

            try:
                with patch('server.A2CTrainer', return_value=mock_trainer):
                    with patch('server.trainer', None):
                        with test_client.websocket_connect("/ws") as websocket:
                            websocket.receive_json()

                            websocket.send_json({
                                "command": "load_model",
                                "name": "test_model"
                            })
                            data = websocket.receive_json()

                            assert data["type"] == "model_loaded"
                            assert data["name"] == "test_model"
                            assert "stats" in data
                            assert "history" in data
            finally:
                server.models_dir = original_dir

    def test_load_model_not_found(self, test_client, tmp_path):
        """Test loading non-existent model."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            original_dir = server.models_dir
            server.models_dir = tmp_path

            try:
                with test_client.websocket_connect("/ws") as websocket:
                    websocket.receive_json()

                    websocket.send_json({
                        "command": "load_model",
                        "name": "nonexistent"
                    })
                    data = websocket.receive_json()

                    assert data["type"] == "error"
                    assert "not found" in data["message"].lower()
            finally:
                server.models_dir = original_dir

    def test_load_model_no_name(self, test_client):
        """Test loading model without providing name."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()

                websocket.send_json({"command": "load_model"})
                # Should handle gracefully (no response or error)

    def test_load_model_empty_name(self, test_client):
        """Test loading model with empty name."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()

                websocket.send_json({
                    "command": "load_model",
                    "name": ""
                })
                # Should handle gracefully

    def test_load_model_corrupted_file(self, test_client, tmp_path):
        """Test loading corrupted model file."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            # Create corrupted model file
            (tmp_path / "corrupted.pt").write_bytes(b"not valid model data")

            mock_trainer = MagicMock()
            mock_trainer.load_model.side_effect = Exception("Failed to load model")

            original_dir = server.models_dir
            server.models_dir = tmp_path

            try:
                with patch('server.A2CTrainer', return_value=mock_trainer):
                    with patch('server.trainer', None):
                        with test_client.websocket_connect("/ws") as websocket:
                            websocket.receive_json()

                            websocket.send_json({
                                "command": "load_model",
                                "name": "corrupted"
                            })
                            data = websocket.receive_json()

                            assert data["type"] == "error"
                            assert "failed to load" in data["message"].lower()
            finally:
                server.models_dir = original_dir

    def test_load_model_with_existing_trainer(self, test_client, tmp_path):
        """Test loading model when trainer already exists."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            (tmp_path / "model.pt").write_bytes(b"model")

            existing_trainer = MagicMock()
            existing_trainer.get_training_stats.return_value = {"episode": 0}
            existing_trainer.get_history.return_value = {"episode_rewards": []}
            existing_trainer.get_network_info.return_value = {"layers": [], "total_params": 0}

            original_dir = server.models_dir
            server.models_dir = tmp_path

            try:
                with patch('server.trainer', existing_trainer):
                    with test_client.websocket_connect("/ws") as websocket:
                        websocket.receive_json()

                        websocket.send_json({
                            "command": "load_model",
                            "name": "model"
                        })
                        data = websocket.receive_json()

                        # Should load into existing trainer
                        assert data["type"] == "model_loaded"
                        existing_trainer.load_model.assert_called_once()
            finally:
                server.models_dir = original_dir


class TestListModelsFunction:
    """Tests for list_models function."""

    def test_list_models_empty_dir(self, tmp_path):
        """Test listing models from empty directory."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            original_dir = server.models_dir
            server.models_dir = tmp_path

            try:
                result = server.list_models()
                assert result == []
            finally:
                server.models_dir = original_dir

    def test_list_models_with_files(self, tmp_path):
        """Test listing models with files present."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            # Create model files
            (tmp_path / "model1.pt").write_bytes(b"a")
            (tmp_path / "model2.pt").write_bytes(b"bb")

            original_dir = server.models_dir
            server.models_dir = tmp_path

            try:
                result = server.list_models()

                assert len(result) == 2
                names = [m["name"] for m in result]
                assert "model1" in names
                assert "model2" in names
            finally:
                server.models_dir = original_dir

    def test_list_models_returns_correct_info(self, tmp_path):
        """Test that list_models returns correct file info."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server

            (tmp_path / "test.pt").write_bytes(b"x" * 500)

            original_dir = server.models_dir
            server.models_dir = tmp_path

            try:
                result = server.list_models()

                assert len(result) == 1
                model = result[0]

                assert model["name"] == "test"
                assert model["size"] == 500
                assert "modified" in model
                assert isinstance(model["modified"], float)
            finally:
                server.models_dir = original_dir
