                  #!/usr/bin/env python3
"""
High-speed parallel training script for Neural Battle
Uses vectorized environments for maximum throughput
"""

import argparse
import time
from pathlib import Path
from datetime import datetime

import torch
import numpy as np

from game_env import GameConfig
from a2c_parallel import ParallelA2CTrainer, ParallelTrainingConfig


def train(
    num_updates: int = 1000000,
    num_envs: int = 128,
    n_steps: int = 256,
    save_interval: int = 1000,
    log_interval: int = 100,
    model_dir: str = "models",
    model_name: str = None,
    load_model: str = None,
    device: str = "auto",
    use_multiprocessing: bool = True,
):
    """
    High-speed parallel training loop.

    Args:
        num_updates: Total number of network updates
        num_envs: Number of parallel environments
        n_steps: Steps per environment before each update
        save_interval: Save model every N updates
        log_interval: Print stats every N updates
        model_dir: Directory to save models
        model_name: Model name prefix (default: timestamp)
        load_model: Path to load existing model
        device: Device to use (auto/cpu/cuda)
        use_multiprocessing: Use multiprocessing for envs
    """
    # Auto-detect device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 70)
    print("Neural Battle - Parallel Training")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Parallel environments: {num_envs}")
    print(f"Steps per update: {n_steps}")
    print(f"Batch size: {num_envs * n_steps}")
    print(f"Total updates: {num_updates}")
    print(f"Multiprocessing: {use_multiprocessing}")
    print()

    # Create configs
    game_config = GameConfig()  # 75x75 map

    train_config = ParallelTrainingConfig(
        num_envs=num_envs,
        n_steps=n_steps,
        num_updates=num_updates,
        learning_rate=2.5e-4,
        gamma=0.99,
        gae_lambda=0.95,
        entropy_coef=0.01,
        value_coef=0.5,
        max_grad_norm=0.5,
        hidden_size=256,
        log_interval=log_interval,
        save_interval=save_interval,
        use_multiprocessing=use_multiprocessing,
    )

    print(f"Map size: {game_config.grid_size}x{game_config.grid_size}")
    print(f"Obstacles: {game_config.num_obstacles}")
    print()

    # Create trainer
    trainer = ParallelA2CTrainer(
        game_config=game_config,
        train_config=train_config,
        device=device,
    )

    print(f"State dim: {trainer.vec_env.state_dim}")
    print(f"Action dim: {trainer.vec_env.action_dim}")
    print(f"Network params: {sum(p.numel() for p in trainer.network.parameters()):,}")
    print()

    # Load existing model if specified
    if load_model:
        print(f"Loading model: {load_model}")
        trainer.load_model(load_model)
        print(f"Resumed from update {trainer.update_count}")

    # Setup model directory
    model_dir = Path(model_dir)
    model_dir.mkdir(exist_ok=True)

    if model_name is None:
        model_name = datetime.now().strftime("%Y%m%d_%H%M%S") + "_parallel"

    # Training stats
    start_time = time.time()
    start_update = trainer.update_count
    start_steps = trainer.total_steps
    best_avg_apples = 0.0

    print(f"Starting training from update {start_update + 1}...")
    print("-" * 70)

    try:
        for i in range(num_updates):
            # Run one training step
            info = trainer.train_step()
            current_update = trainer.update_count

            # Print progress
            if current_update % log_interval == 0:
                elapsed = time.time() - start_time
                updates_done = current_update - start_update
                steps_done = trainer.total_steps - start_steps

                updates_per_sec = updates_done / elapsed if elapsed > 0 else 0
                steps_per_sec = steps_done / elapsed if elapsed > 0 else 0

                stats = trainer.get_training_stats()

                print(
                    f"Update {current_update:5d} | "
                    f"Steps: {trainer.total_steps:8d} | "
                    f"Episodes: {trainer.total_episodes:6d} | "
                    f"Reward: {stats['avg_reward']:7.1f} | "
                    f"Apples: {stats['avg_apples']:5.2f} | "
                    f"Entropy: {stats['avg_entropy']:.3f} | "
                    f"Speed: {steps_per_sec:.0f} sps"
                )

            # Save model periodically
            if current_update % save_interval == 0:
                save_path = model_dir / f"{model_name}_update{current_update}.pt"
                trainer.save_model(str(save_path))
                print(f"  -> Saved: {save_path}")

                # Also save as "latest"
                latest_path = model_dir / f"{model_name}_latest.pt"
                trainer.save_model(str(latest_path))

            # Save best model
            stats = trainer.get_training_stats()
            if stats['avg_apples'] > best_avg_apples and current_update > 50:
                best_avg_apples = stats['avg_apples']
                best_path = model_dir / f"{model_name}_best.pt"
                trainer.save_model(str(best_path))
                print(f"  -> New best! Avg apples: {best_avg_apples:.2f}")

    except KeyboardInterrupt:
        print("\n" + "-" * 70)
        print("Training interrupted by user")

    # Final save
    final_path = model_dir / f"{model_name}_final.pt"
    trainer.save_model(str(final_path))

    # Print summary
    elapsed = time.time() - start_time
    total_updates = trainer.update_count - start_update
    total_steps = trainer.total_steps - start_steps

    print("=" * 70)
    print("Training Complete!")
    print("=" * 70)
    print(f"Total updates: {total_updates}")
    print(f"Total steps: {total_steps:,}")
    print(f"Total episodes: {trainer.total_episodes}")
    print(f"Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"Average speed: {total_steps/elapsed:,.0f} steps/sec")
    print(f"Final model saved: {final_path}")
    print()

    stats = trainer.get_training_stats()
    print("Final Stats:")
    print(f"  Avg Reward: {stats['avg_reward']:.1f}")
    print(f"  Avg Apples: {stats['avg_apples']:.2f}")
    print(f"  Avg Length: {stats['avg_length']:.1f}")
    print(f"  Best Avg Apples: {best_avg_apples:.2f}")

    trainer.close()


def main():
    parser = argparse.ArgumentParser(
        description="Parallel training for Neural Battle",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "-u", "--updates",
        type=int,
        default=1000000,
        help="Number of network updates"
    )

    parser.add_argument(
        "-e", "--envs",
        type=int,
        default=128,
        help="Number of parallel environments"
    )

    parser.add_argument(
        "-s", "--steps",
        type=int,
        default=256,
        help="Steps per environment before update"
    )

    parser.add_argument(
        "--save-interval",
        type=int,
        default=1000,
        help="Save model every N updates"
    )

    parser.add_argument(
        "--log-interval",
        type=int,
        default=100,
        help="Print stats every N updates"
    )

    parser.add_argument(
        "-d", "--model-dir",
        type=str,
        default="models",
        help="Directory to save models"
    )

    parser.add_argument(
        "-n", "--name",
        type=str,
        default=None,
        help="Model name prefix"
    )

    parser.add_argument(
        "-l", "--load",
        type=str,
        default=None,
        help="Load existing model to continue training"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to use for training"
    )

    parser.add_argument(
        "--no-multiprocessing",
        action="store_true",
        help="Disable multiprocessing (use sync envs)"
    )

    args = parser.parse_args()

    train(
        num_updates=args.updates,
        num_envs=args.envs,
        n_steps=args.steps,
        save_interval=args.save_interval,
        log_interval=args.log_interval,
        model_dir=args.model_dir,
        model_name=args.name,
        load_model=args.load,
        device=args.device,
        use_multiprocessing=not args.no_multiprocessing,
    )


if __name__ == "__main__":
    main()
