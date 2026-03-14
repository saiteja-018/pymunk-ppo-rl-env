"""
Evaluate a trained PPO agent on the Double Inverted Pendulum environment.

Usage:
    python evaluate.py --model_path models/ppo_model.zip
    python evaluate.py --model_path models/ppo_model.zip --record --gif_path media/agent_final.gif
"""

import argparse
import os

import numpy as np
from stable_baselines3 import PPO

from environment import DoublePendulumEnv


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained PPO agent")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to saved PPO model (.zip)",
    )
    parser.add_argument(
        "--episodes", type=int, default=5, help="Number of episodes to run"
    )
    parser.add_argument(
        "--max_steps", type=int, default=1000, help="Max steps per episode"
    )
    parser.add_argument(
        "--record", action="store_true", help="Record frames for a GIF"
    )
    parser.add_argument(
        "--gif_path",
        type=str,
        default="media/agent_final.gif",
        help="Output GIF file path",
    )
    parser.add_argument(
        "--reward_type",
        type=str,
        default="shaped",
        choices=["baseline", "shaped"],
        help="Reward function used (for environment creation)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without display (for recording only)",
    )
    args = parser.parse_args()

    render_mode = None if args.headless else "human"
    env = DoublePendulumEnv(reward_type=args.reward_type, render_mode=render_mode)

    model = PPO.load(args.model_path, env=env)

    frames = []

    for ep in range(args.episodes):
        obs, _ = env.reset()
        total_reward = 0.0

        for step in range(args.max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if render_mode == "human":
                env.render()

            if args.record:
                frame = env.get_frame()
                frames.append(frame)

            if terminated or truncated:
                break

        print(f"Episode {ep + 1}: reward={total_reward:.2f}, steps={step + 1}")

    # save GIF if recording
    if args.record and frames:
        os.makedirs(os.path.dirname(args.gif_path) or ".", exist_ok=True)
        import imageio
        # sample every other frame to reduce size
        sampled = frames[::2] if len(frames) > 100 else frames
        imageio.mimsave(args.gif_path, sampled, fps=30, loop=0)
        print(f"GIF saved to {args.gif_path}")

    env.close()


if __name__ == "__main__":
    main()
