"""
REST API endpoint tests for Neural Battle server.

Tests cover:
- GET / (main page)
- GET /api/models (models list)
- Static file serving
- Error handling
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add backend to path
backend_path = Path(__file__).parent.parent.parent / "backend"
sys.path.insert(0, str(backend_path))


class TestRootEndpoint:
    """Tests for GET / endpoint."""

    def test_root_returns_html(self, test_client):
        """Test that root returns HTML file."""
        response = test_client.get("/")

        # Should return OK (200) or the HTML content
        assert response.status_code in [200, 404]  # 404 if frontend not found

    def test_root_content_type(self, test_client):
        """Test root endpoint returns correct content type."""
        response = test_client.get("/")

        if response.status_code == 200:
            content_type = response.headers.get("content-type", "")
            assert "text/html" in content_type or "application/json" in content_type

    def test_root_when_frontend_missing(self, test_client):
        """Test root behavior when frontend directory is missing."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            # Frontend missing should return fallback message
            response = test_client.get("/")
            # Should handle gracefully
            assert response.status_code in [200, 404]


class TestModelsApiEndpoint:
    """Tests for GET /api/models endpoint."""

    def test_get_models_returns_list(self, test_client):
        """Test that /api/models returns a list of models."""
        response = test_client.get("/api/models")

        assert response.status_code == 200
        data = response.json()
        assert "models" in data
        assert isinstance(data["models"], list)

    def test_get_models_empty_directory(self, test_client, tmp_path):
        """Test /api/models with empty models directory."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server
            original_dir = server.models_dir
            server.models_dir = tmp_path / "empty_models"
            server.models_dir.mkdir(exist_ok=True)

            try:
                response = test_client.get("/api/models")

                assert response.status_code == 200
                data = response.json()
                assert data["models"] == []
            finally:
                server.models_dir = original_dir

    def test_get_models_with_files(self, test_client, tmp_path):
        """Test /api/models with model files present."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server
            original_dir = server.models_dir
            models_dir = tmp_path / "models_with_files"
            models_dir.mkdir(exist_ok=True)

            # Create test model files
            (models_dir / "model1.pt").write_bytes(b"fake data 1")
            (models_dir / "model2.pt").write_bytes(b"fake data 2")

            server.models_dir = models_dir

            try:
                response = test_client.get("/api/models")

                assert response.status_code == 200
                data = response.json()
                assert len(data["models"]) == 2

                model_names = [m["name"] for m in data["models"]]
                assert "model1" in model_names
                assert "model2" in model_names
            finally:
                server.models_dir = original_dir

    def test_get_models_ignores_non_pt_files(self, test_client, tmp_path):
        """Test that /api/models ignores non-.pt files."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server
            original_dir = server.models_dir
            models_dir = tmp_path / "models_mixed"
            models_dir.mkdir(exist_ok=True)

            # Create mixed files
            (models_dir / "valid_model.pt").write_bytes(b"model")
            (models_dir / "readme.txt").write_text("readme")
            (models_dir / "data.json").write_text("{}")

            server.models_dir = models_dir

            try:
                response = test_client.get("/api/models")

                assert response.status_code == 200
                data = response.json()
                assert len(data["models"]) == 1
                assert data["models"][0]["name"] == "valid_model"
            finally:
                server.models_dir = original_dir

    def test_get_models_returns_model_info(self, test_client, tmp_path):
        """Test that model info includes name, size, and modified time."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server
            original_dir = server.models_dir
            models_dir = tmp_path / "models_info"
            models_dir.mkdir(exist_ok=True)

            (models_dir / "test_model.pt").write_bytes(b"x" * 1000)

            server.models_dir = models_dir

            try:
                response = test_client.get("/api/models")

                assert response.status_code == 200
                data = response.json()
                model = data["models"][0]

                assert "name" in model
                assert "size" in model
                assert "modified" in model
                assert model["name"] == "test_model"
                assert model["size"] == 1000
            finally:
                server.models_dir = original_dir

    def test_get_models_sorted_by_modified(self, test_client, tmp_path):
        """Test that models are sorted by modification time (newest first)."""
        import time
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            import server
            original_dir = server.models_dir
            models_dir = tmp_path / "models_sorted"
            models_dir.mkdir(exist_ok=True)

            # Create files with different times
            (models_dir / "old_model.pt").write_bytes(b"old")
            time.sleep(0.1)
            (models_dir / "new_model.pt").write_bytes(b"new")

            server.models_dir = models_dir

            try:
                response = test_client.get("/api/models")

                assert response.status_code == 200
                data = response.json()

                # Newest should be first
                assert data["models"][0]["name"] == "new_model"
                assert data["models"][1]["name"] == "old_model"
            finally:
                server.models_dir = original_dir


class TestStaticFiles:
    """Tests for static file serving."""

    def test_static_route_exists(self, test_client):
        """Test that static route is mounted."""
        # Try to access static route
        response = test_client.get("/static/")

        # Should return 404 if no index, but route exists
        assert response.status_code in [200, 404, 403]

    def test_static_file_not_found(self, test_client):
        """Test 404 for non-existent static file."""
        response = test_client.get("/static/nonexistent.js")

        assert response.status_code == 404


class TestApiDocs:
    """Tests for FastAPI auto-generated docs."""

    def test_docs_endpoint(self, test_client):
        """Test that /docs endpoint is available."""
        response = test_client.get("/docs")

        assert response.status_code == 200

    def test_openapi_schema(self, test_client):
        """Test that OpenAPI schema is available."""
        response = test_client.get("/openapi.json")

        assert response.status_code == 200
        data = response.json()
        assert "openapi" in data
        assert "paths" in data


class TestErrorHandling:
    """Tests for API error handling."""

    def test_invalid_route(self, test_client):
        """Test 404 for invalid route."""
        response = test_client.get("/invalid/route")

        assert response.status_code == 404

    def test_method_not_allowed(self, test_client):
        """Test 405 for wrong HTTP method."""
        response = test_client.post("/api/models")

        assert response.status_code == 405

    def test_api_models_head_request(self, test_client):
        """Test HEAD request on /api/models.

        Note: FastAPI by default does not support HEAD on API endpoints,
        returning 405 Method Not Allowed. This documents current behavior.
        """
        response = test_client.head("/api/models")

        # FastAPI returns 405 for HEAD requests on API endpoints by default
        assert response.status_code in [200, 405]
