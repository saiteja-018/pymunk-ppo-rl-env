"""
Generate all project assets: train models, record GIFs, and create reward plot.

Usage:
    python generate_assets.py                       # full run (200k steps)
    python generate_assets.py --timesteps 50000     # shorter run
    python generate_assets.py --skip_training       # only generate GIFs/plot from existing models
"""

import argparse
import os
import subprocess
import sys


def run(cmd: str):
    """Run a command, printing it first."""
    print(f"\n>>> {cmd}")
    result = subprocess.run(cmd, shell=True, env={**os.environ, "SDL_VIDEODRIVER": "dummy"})
    if result.returncode not in (0, 1):  # 1 can come from TF stderr on Windows
        print(f"Command failed with return code {result.returncode}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Generate all project assets")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--initial_timesteps", type=int, default=10_000,
                        help="Timesteps for the 'initial' (early) model")
    parser.add_argument("--skip_training", action="store_true")
    args = parser.parse_args()

    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("media", exist_ok=True)

    if not args.skip_training:
        # ── Train baseline reward ────────────────────────────────────
        run(
            f"python train.py --timesteps {args.timesteps} "
            f"--reward_type baseline --save_path models/ppo_baseline.zip"
        )

        # ── Train shaped reward ──────────────────────────────────────
        run(
            f"python train.py --timesteps {args.timesteps} "
            f"--reward_type shaped --save_path models/ppo_shaped.zip"
        )

        # ── Train an early-stage model for the 'initial' GIF ────────
        run(
            f"python train.py --timesteps {args.initial_timesteps} "
            f"--reward_type shaped --save_path models/ppo_initial.zip"
        )

    # ── Record GIFs ──────────────────────────────────────────────────
    run(
        "python evaluate.py --model_path models/ppo_initial.zip "
        "--episodes 1 --max_steps 200 --record --headless "
        "--gif_path media/agent_initial.gif"
    )

    run(
        "python evaluate.py --model_path models/ppo_shaped.zip "
        "--episodes 1 --max_steps 500 --record --headless "
        "--gif_path media/agent_final.gif"
    )

    # ── Generate reward comparison plot ──────────────────────────────
    run("python plot_rewards.py")

    print("\n✓ All assets generated successfully!")
    print("  - models/ppo_baseline.zip")
    print("  - models/ppo_shaped.zip")
    print("  - models/ppo_initial.zip")
    print("  - media/agent_initial.gif")
    print("  - media/agent_final.gif")
    print("  - reward_comparison.png")


if __name__ == "__main__":
    main()
