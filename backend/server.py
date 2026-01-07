"""
WebSocket Server for Neural Battle Visualization
"""

import asyncio
import json
from pathlib import Path
from typing import Set, Optional
import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import uvicorn

from game_env import GameEnv
from a2c_trainer import A2CTrainer


app = FastAPI(title="Neural Battle Server")

# Global state
trainer: Optional[A2CTrainer] = None
connected_clients: Set[WebSocket] = set()
training_task: Optional[asyncio.Task] = None
demo_task: Optional[asyncio.Task] = None
is_demo_running: bool = False
game_speed: float = 1.0  # 1.0 = normal, 2.0 = 2x speed, etc.
models_dir = Path("models")
models_dir.mkdir(exist_ok=True)


async def broadcast(message: dict):
    """Broadcast message to all connected clients."""
    if not connected_clients:
        return

    message_str = json.dumps(message)
    disconnected = set()

    for client in connected_clients:
        try:
            await client.send_text(message_str)
        except Exception:
            disconnected.add(client)

    for client in disconnected:
        connected_clients.discard(client)


async def training_loop():
    """Main training loop."""
    global trainer

    while trainer and trainer.training:
        if trainer.paused:
            await asyncio.sleep(0.1)
            continue

        # Run one episode
        try:
            info = trainer.train_step()

            # Broadcast episode end
            await broadcast({
                'type': 'episode_end',
                'data': info,
                'stats': trainer.get_training_stats(),
            })

            # Small delay between episodes based on speed
            await asyncio.sleep(0.1 / game_speed)

        except Exception as e:
            print(f"Training error: {e}")
            trainer.training = False
            await broadcast({
                'type': 'error',
                'message': str(e),
            })
            break


def create_step_callback():
    """Create callback for step updates."""
    last_broadcast_time = [0]
    min_interval = 0.033  # ~30fps max

    async def async_callback(data):
        current_time = time.time()
        if current_time - last_broadcast_time[0] >= min_interval / game_speed:
            await broadcast({
                'type': 'game_step',
                'data': data,
            })
            last_broadcast_time[0] = current_time

    def callback(data):
        asyncio.create_task(async_callback(data))

    return callback


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time communication."""
    global trainer, training_task, demo_task, is_demo_running, game_speed

    await websocket.accept()
    connected_clients.add(websocket)

    try:
        # Send initial state
        await websocket.send_json({
            'type': 'connected',
            'message': 'Connected to Neural Battle Server',
            'models': list_models(),
        })

        while True:
            data = await websocket.receive_json()
            command = data.get('command')

            if command == 'start_training':
                # Cancel running demo if any
                if is_demo_running and demo_task:
                    demo_task.cancel()
                    is_demo_running = False

                # Start new training
                if trainer and trainer.training:
                    trainer.training = False
                    if training_task:
                        training_task.cancel()

                trainer = A2CTrainer()
                trainer.training = True
                trainer.on_step_callback = create_step_callback()

                await websocket.send_json({
                    'type': 'training_started',
                    'network_info': trainer.get_network_info(),
                })

                training_task = asyncio.create_task(training_loop())

            elif command == 'stop_training':
                if trainer:
                    trainer.training = False
                await websocket.send_json({
                    'type': 'training_stopped',
                })

            elif command == 'pause_training':
                if trainer:
                    trainer.paused = True
                await websocket.send_json({
                    'type': 'training_paused',
                })

            elif command == 'resume_training':
                if trainer:
                    trainer.paused = False
                await websocket.send_json({
                    'type': 'training_resumed',
                })

            elif command == 'set_speed':
                game_speed = float(data.get('speed', 1.0))
                await websocket.send_json({
                    'type': 'speed_changed',
                    'speed': game_speed,
                })

            elif command == 'save_model':
                if trainer:
                    name = data.get('name', f'model_{trainer.episode}')
                    path = models_dir / f"{name}.pt"
                    trainer.save_model(str(path))
                    await websocket.send_json({
                        'type': 'model_saved',
                        'name': name,
                        'models': list_models(),
                    })

            elif command == 'load_model':
                name = data.get('name')
                if name:
                    path = models_dir / f"{name}.pt"
                    if path.exists():
                        try:
                            if trainer is None:
                                trainer = A2CTrainer()
                            trainer.load_model(str(path))
                            trainer.training = False
                            await websocket.send_json({
                                'type': 'model_loaded',
                                'name': name,
                                'stats': trainer.get_training_stats(),
                                'history': trainer.get_history(),
                                'network_info': trainer.get_network_info(),
                            })
                        except Exception as e:
                            await websocket.send_json({
                                'type': 'error',
                                'message': f'Failed to load model: {str(e)}',
                            })
                    else:
                        await websocket.send_json({
                            'type': 'error',
                            'message': f'Model not found: {name}',
                        })

            elif command == 'play_demo':
                # Prevent demo during training
                if trainer and trainer.training:
                    await websocket.send_json({
                        'type': 'error',
                        'message': 'Cannot start demo while training is running',
                    })
                    continue

                # Prevent multiple demos
                if is_demo_running:
                    await websocket.send_json({
                        'type': 'error',
                        'message': 'Demo is already running',
                    })
                    continue

                # Run one episode with loaded model (no training)
                if trainer:
                    # Capture trainer reference to avoid closure issues
                    current_trainer = trainer
                    current_game_config = trainer.game_config

                    async def run_demo(demo_trainer: A2CTrainer, config):
                        global is_demo_running
                        is_demo_running = True

                        try:
                            demo_trainer.paused = False
                            demo_trainer.training = False

                            # Run demo episode
                            env = GameEnv(config)
                            state = env.reset()

                            print(f"Demo started: evader={env.evader_pos}, chaser={env.chaser_pos}")

                            # Send initial state
                            await broadcast({
                                'type': 'demo_frame',
                                'data': env.get_game_state(),
                                'step': 0,
                            })

                            step_count = 0
                            max_steps = 500  # Prevent infinite loops

                            while not env.done and step_count < max_steps and is_demo_running:
                                action = demo_trainer.get_action(state, deterministic=True)
                                state, reward, done, info = env.step(action)
                                step_count += 1

                                # Send frame every step
                                game_state = env.get_game_state()
                                if step_count % 20 == 0:  # Log every 20 steps
                                    print(f"  Step {step_count}: evader={game_state['evader_pos']}, chaser={game_state['chaser_pos']}, clients={len(connected_clients)}")

                                # Send frame to all clients
                                message_str = json.dumps({
                                    'type': 'demo_frame',
                                    'data': game_state,
                                    'step': step_count,
                                })

                                for client in list(connected_clients):
                                    try:
                                        await client.send_text(message_str)
                                    except Exception as e:
                                        print(f"Failed to send to client: {e}")
                                        connected_clients.discard(client)

                                # Yield to event loop and delay
                                await asyncio.sleep(0.1 / game_speed)

                            print(f"Demo ended: survived={not env.caught}, steps={env.steps}")

                            await broadcast({
                                'type': 'demo_end',
                                'survived': not env.caught,
                                'steps': env.steps,
                            })
                        except asyncio.CancelledError:
                            print("Demo cancelled")
                            await broadcast({
                                'type': 'demo_cancelled',
                            })
                        finally:
                            is_demo_running = False

                    # Start demo as background task with captured references
                    demo_task = asyncio.create_task(run_demo(current_trainer, current_game_config))

                    await websocket.send_json({
                        'type': 'demo_started',
                    })
                else:
                    await websocket.send_json({
                        'type': 'error',
                        'message': 'No model loaded. Please load a model first.',
                    })

            elif command == 'stop_demo':
                if is_demo_running and demo_task:
                    demo_task.cancel()
                    is_demo_running = False
                    await websocket.send_json({
                        'type': 'demo_stopped',
                    })

            elif command == 'get_stats':
                if trainer:
                    await websocket.send_json({
                        'type': 'stats',
                        'stats': trainer.get_training_stats(),
                        'history': trainer.get_history(),
                    })

            elif command == 'get_models':
                await websocket.send_json({
                    'type': 'models_list',
                    'models': list_models(),
                })

            elif command == 'reset':
                if trainer:
                    trainer.training = False
                    if training_task:
                        training_task.cancel()
                trainer = None
                await websocket.send_json({
                    'type': 'reset_complete',
                })

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        connected_clients.discard(websocket)


def list_models():
    """List available saved models."""
    models = []
    for path in models_dir.glob("*.pt"):
        models.append({
            'name': path.stem,
            'size': path.stat().st_size,
            'modified': path.stat().st_mtime,
        })
    return sorted(models, key=lambda x: x['modified'], reverse=True)


# Serve static files (frontend)
frontend_dir = Path(__file__).parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")


@app.get("/")
async def root():
    """Serve the main page."""
    index_path = frontend_dir / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "Neural Battle Server", "docs": "/docs"}


@app.get("/api/models")
async def get_models():
    """Get list of saved models."""
    return {"models": list_models()}


if __name__ == "__main__":
    print("Starting Neural Battle Server...")
    print("Open http://localhost:8000 in your browser")
    uvicorn.run(app, host="0.0.0.0", port=8000)
