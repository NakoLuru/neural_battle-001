#!/usr/bin/env python3
"""
High-speed training script for Neural Battle
No visualization overhead, pure training performance
"""

import argparse
import time
from pathlib import Path
from datetime import datetime

import torch
import numpy as np

from game_env import GameEnv, GameConfig
from a2c_trainer import A2CTrainer, TrainingConfig


def train(
    episodes: int = 10000,
    save_interval: int = 1000,
    print_interval: int = 100,
    model_dir: str = "models",
    model_name: str = None,
    load_model: str = None,
    device: str = "auto",
):
    """
    High-speed training loop.

    Args:
        episodes: Total episodes to train
        save_interval: Save model every N episodes
        print_interval: Print stats every N episodes
        model_dir: Directory to save models
        model_name: Model name prefix (default: timestamp)
        load_model: Path to load existing model
        device: Device to use (auto/cpu/cuda)
    """
    # Auto-detect device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("Neural Battle - High Speed Training")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Episodes: {episodes}")
    print(f"Save interval: {save_interval}")
    print()

    # Create trainer with updated config for larger map
    game_config = GameConfig()  # 75x75 map with 80 obstacles
    train_config = TrainingConfig(
        learning_rate=1e-4,    # Lower for stability
        gamma=0.99,
        entropy_coef=0.05,     # Higher for more exploration
        n_steps=16,            # Longer trajectories
        hidden_size=256,       # Larger for more complex state
    )

    print(f"Map size: {game_config.grid_size}x{game_config.grid_size}")
    print(f"Obstacles: {game_config.num_obstacles}")
    print(f"State dim: 3908 (4 frames x 977: 31x31 view + positions + directions + borders)")
    print()

    trainer = A2CTrainer(
        game_config=game_config,
        train_config=train_config,
        device=device,
    )

    # Load existing model if specified
    if load_model:
        print(f"Loading model: {load_model}")
        trainer.load_model(load_model)
        print(f"Resumed from episode {trainer.episode}")

    # Setup model directory
    model_dir = Path(model_dir)
    model_dir.mkdir(exist_ok=True)

    if model_name is None:
        model_name = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Training stats
    start_time = time.time()
    start_episode = trainer.episode
    best_avg_apples = 0

    print(f"Starting training from episode {start_episode + 1}...")
    print("-" * 60)

    try:
        for i in range(episodes):
            # Run one episode
            info = trainer.train_step()

            current_episode = trainer.episode

            # Print progress
            if current_episode % print_interval == 0:
                elapsed = time.time() - start_time
                eps_per_sec = (current_episode - start_episode) / elapsed if elapsed > 0 else 0
                stats = trainer.get_training_stats()

                print(
                    f"Episode {current_episode:6d} | "
                    f"Reward: {stats['avg_reward']:8.1f} | "
                    f"Apples: {stats['avg_apples']:5.2f} | "
                    f"Length: {stats['avg_length']:6.1f} | "
                    f"Entropy: {stats['avg_entropy']:.3f} | "
                    f"Speed: {eps_per_sec:.1f} ep/s"
                )

            # Save model periodically
            if current_episode % save_interval == 0:
                save_path = model_dir / f"{model_name}_ep{current_episode}.pt"
                trainer.save_model(str(save_path))
                print(f"  -> Saved: {save_path}")

                # Also save as "latest"
                latest_path = model_dir / f"{model_name}_latest.pt"
                trainer.save_model(str(latest_path))

            # Save best model
            stats = trainer.get_training_stats()
            if stats['avg_apples'] > best_avg_apples and current_episode > 100:
                best_avg_apples = stats['avg_apples']
                best_path = model_dir / f"{model_name}_best.pt"
                trainer.save_model(str(best_path))
                print(f"  -> New best! Avg apples: {best_avg_apples:.2f}")

    except KeyboardInterrupt:
        print("\n" + "-" * 60)
        print("Training interrupted by user")

    # Final save
    final_path = model_dir / f"{model_name}_final.pt"
    trainer.save_model(str(final_path))

    # Print summary
    elapsed = time.time() - start_time
    total_episodes = trainer.episode - start_episode

    print("=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Total episodes: {total_episodes}")
    print(f"Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"Average speed: {total_episodes/elapsed:.1f} episodes/sec")
    print(f"Final model saved: {final_path}")
    print()

    stats = trainer.get_training_stats()
    print("Final Stats:")
    print(f"  Avg Reward: {stats['avg_reward']:.1f}")
    print(f"  Avg Apples: {stats['avg_apples']:.2f}")
    print(f"  Avg Length: {stats['avg_length']:.1f}")
    print(f"  Best Avg Apples: {best_avg_apples:.2f}")


def main():
    parser = argparse.ArgumentParser(
        description="High-speed training for Neural Battle",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "-e", "--episodes",
        type=int,
        default=10000,
        help="Number of episodes to train"
    )

    parser.add_argument(
        "-s", "--save-interval",
        type=int,
        default=1000,
        help="Save model every N episodes"
    )

    parser.add_argument(
        "-p", "--print-interval",
        type=int,
        default=100,
        help="Print stats every N episodes"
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

    args = parser.parse_args()

    train(
        episodes=args.episodes,
        save_interval=args.save_interval,
        print_interval=args.print_interval,
        model_dir=args.model_dir,
        model_name=args.name,
        load_model=args.load,
        device=args.device,
    )


if __name__ == "__main__":
    main()
