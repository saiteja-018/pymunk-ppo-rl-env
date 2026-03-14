"""
Train a PPO agent on the Double Inverted Pendulum environment.

Usage:
    python train.py --timesteps 200000 --reward_type shaped --save_path models/ppo_model.zip
"""

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

from environment import DoublePendulumEnv


class MetricsLogger(BaseCallback):
    """Logs episode reward statistics to a CSV file during training."""

    def __init__(self, log_path: str, verbose: int = 0):
        super().__init__(verbose)
        self.log_path = log_path
        self._header_written = False

    def _on_training_start(self):
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        with open(self.log_path, "w") as f:
            f.write("timesteps,ep_rew_mean,ep_len_mean\n")
        self._header_written = True

    def _on_step(self) -> bool:
        # only log when there are completed episodes in the logger
        if len(self.model.ep_info_buffer) > 0 and self.n_calls % 512 == 0:
            ep_rewards = [ep["r"] for ep in self.model.ep_info_buffer]
            ep_lengths = [ep["l"] for ep in self.model.ep_info_buffer]
            mean_rew = sum(ep_rewards) / len(ep_rewards)
            mean_len = sum(ep_lengths) / len(ep_lengths)
            with open(self.log_path, "a") as f:
                f.write(f"{self.num_timesteps},{mean_rew:.4f},{mean_len:.4f}\n")
        return True


def main():
    parser = argparse.ArgumentParser(description="Train PPO on DoublePendulumEnv")
    parser.add_argument(
        "--timesteps", type=int, default=200_000, help="Total training timesteps"
    )
    parser.add_argument(
        "--reward_type",
        type=str,
        default="shaped",
        choices=["baseline", "shaped"],
        help="Reward function type",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default="models/ppo_model.zip",
        help="Path to save the trained model",
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default="logs",
        help="Directory for training logs",
    )
    args = parser.parse_args()

    # ensure output directories exist
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # build environment
    env = DoublePendulumEnv(reward_type=args.reward_type)
    env = Monitor(env, filename=os.path.join(args.log_dir, f"monitor_{args.reward_type}"))

    # CSV log path
    csv_path = os.path.join(args.log_dir, f"training_{args.reward_type}.csv")

    # create PPO agent
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        device="cpu",
    )

    # train
    print(f"Starting training: {args.timesteps} timesteps, reward_type={args.reward_type}")
    metrics_cb = MetricsLogger(log_path=csv_path)
    model.learn(total_timesteps=args.timesteps, callback=metrics_cb)

    # save
    model.save(args.save_path)
    print(f"Model saved to {args.save_path}")
    print(f"Training logs saved to {csv_path}")

    env.close()


if __name__ == "__main__":
    main()
