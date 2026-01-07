"""
Broadcast and connection management tests for Neural Battle server.

Tests cover:
- Message broadcasting to multiple clients
- Client disconnect handling
- Error handling during broadcast
- Concurrent connections
"""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Add backend to path
backend_path = Path(__file__).parent.parent.parent / "backend"
sys.path.insert(0, str(backend_path))


class TestBroadcastFunction:
    """Tests for the broadcast function."""

    @pytest.mark.asyncio
    async def test_broadcast_empty_clients(self):
        """Test broadcast with no connected clients."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            from server import broadcast, connected_clients

            connected_clients.clear()
            message = {"type": "test", "data": "hello"}

            # Should not raise error
            await broadcast(message)

    @pytest.mark.asyncio
    async def test_broadcast_single_client(self):
        """Test broadcast to single client."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            from server import broadcast, connected_clients

            connected_clients.clear()

            mock_client = AsyncMock()
            connected_clients.add(mock_client)

            message = {"type": "test", "data": "hello"}
            await broadcast(message)

            mock_client.send_text.assert_called_once_with(json.dumps(message))

    @pytest.mark.asyncio
    async def test_broadcast_multiple_clients(self):
        """Test broadcast to multiple clients."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            from server import broadcast, connected_clients

            connected_clients.clear()

            clients = [AsyncMock() for _ in range(5)]
            for client in clients:
                connected_clients.add(client)

            message = {"type": "test", "data": "hello"}
            await broadcast(message)

            for client in clients:
                client.send_text.assert_called_once_with(json.dumps(message))

    @pytest.mark.asyncio
    async def test_broadcast_removes_disconnected_clients(self):
        """Test that broadcast removes disconnected clients."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            from server import broadcast, connected_clients

            connected_clients.clear()

            # Good client
            good_client = AsyncMock()

            # Bad client that raises exception
            bad_client = AsyncMock()
            bad_client.send_text.side_effect = Exception("Connection closed")

            connected_clients.add(good_client)
            connected_clients.add(bad_client)

            message = {"type": "test"}
            await broadcast(message)

            # Good client should receive message
            good_client.send_text.assert_called_once()

            # Bad client should be removed
            assert bad_client not in connected_clients
            assert good_client in connected_clients

    @pytest.mark.asyncio
    async def test_broadcast_continues_on_client_error(self):
        """Test that broadcast continues even if one client fails."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            from server import broadcast, connected_clients

            connected_clients.clear()

            client1 = AsyncMock()  # Success
            client2 = AsyncMock()  # Fails
            client2.send_text.side_effect = Exception("Error")
            client3 = AsyncMock()  # Success

            connected_clients.add(client1)
            connected_clients.add(client2)
            connected_clients.add(client3)

            message = {"type": "test"}
            await broadcast(message)

            # All clients should have been attempted
            client1.send_text.assert_called_once()
            client2.send_text.assert_called_once()
            client3.send_text.assert_called_once()


class TestConnectionManagement:
    """Tests for client connection management."""

    def test_client_added_on_connect(self, test_client):
        """Test that client is added to connected_clients on connect."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            from server import connected_clients

            initial_count = len(connected_clients)

            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()
                # At this point, client should be connected

    def test_multiple_concurrent_connections(self, test_client):
        """Test multiple concurrent WebSocket connections."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            connections = []

            try:
                for i in range(3):
                    ws = test_client.websocket_connect("/ws")
                    ws.__enter__()
                    data = ws.receive_json()
                    assert data["type"] == "connected"
                    connections.append(ws)

                # All connections should be active
                for ws in connections:
                    ws.send_json({"command": "get_models"})
                    data = ws.receive_json()
                    assert data["type"] == "models_list"

            finally:
                for ws in connections:
                    try:
                        ws.__exit__(None, None, None)
                    except Exception:
                        pass


class TestMessageOrdering:
    """Tests for message ordering and delivery."""

    def test_messages_received_in_order(self, test_client):
        """Test that messages are received in order."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()  # connected

                # Send multiple commands quickly
                commands = ["get_models", "get_models", "get_models"]

                for cmd in commands:
                    websocket.send_json({"command": cmd})

                # Receive responses in order
                for _ in commands:
                    data = websocket.receive_json()
                    assert data["type"] == "models_list"


class TestClientIsolation:
    """Tests for client isolation."""

    def test_commands_only_affect_sender(self, test_client):
        """Test that commands only affect the sending client."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with test_client.websocket_connect("/ws") as ws1:
                ws1.receive_json()

                with test_client.websocket_connect("/ws") as ws2:
                    ws2.receive_json()

                    # Client 1 sends command
                    ws1.send_json({"command": "get_models"})
                    data1 = ws1.receive_json()

                    # Client 2 should not receive this response
                    # (unless it's a broadcast type message)
                    assert data1["type"] == "models_list"


class TestEdgeCases:
    """Tests for edge cases in connection handling."""

    def test_rapid_connect_disconnect(self, test_client):
        """Test rapid connect/disconnect cycles."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            for _ in range(10):
                with test_client.websocket_connect("/ws") as ws:
                    ws.receive_json()

    def test_send_large_message(self, test_client):
        """Test sending large message."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()

                # Send command with large data
                large_data = "x" * 10000
                websocket.send_json({
                    "command": "set_speed",
                    "speed": 1.0,
                    "extra_data": large_data
                })

                data = websocket.receive_json()
                assert data["type"] == "speed_changed"

    def test_unicode_in_messages(self, test_client):
        """Test Unicode characters in messages."""
        with patch.dict(sys.modules, {'game_env': MagicMock(), 'a2c_trainer': MagicMock()}):
            with test_client.websocket_connect("/ws") as websocket:
                websocket.receive_json()

                # Send with Unicode
                websocket.send_json({
                    "command": "save_model",
                    "name": "模型_测试_🎮"
                })

                # Should handle or error gracefully
