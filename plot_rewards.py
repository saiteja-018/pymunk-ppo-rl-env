"""
Plot reward comparison curves for baseline vs shaped reward training.

Reads CSV logs from logs/ and produces reward_comparison.png.

Usage:
    python plot_rewards.py
    python plot_rewards.py --baseline_log logs/training_baseline.csv --shaped_log logs/training_shaped.csv
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import pandas as pd


def smooth(values, window=20):
    """Simple moving average for noisy curves."""
    if len(values) < window:
        return values
    return values.rolling(window=window, min_periods=1).mean()


def main():
    parser = argparse.ArgumentParser(description="Plot reward comparison")
    parser.add_argument(
        "--baseline_log",
        type=str,
        default="logs/training_baseline.csv",
        help="Path to baseline training CSV",
    )
    parser.add_argument(
        "--shaped_log",
        type=str,
        default="logs/training_shaped.csv",
        help="Path to shaped training CSV",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="reward_comparison.png",
        help="Output image path",
    )
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(10, 6))

    for label, path, color in [
        ("Baseline Reward", args.baseline_log, "#e74c3c"),
        ("Shaped Reward", args.shaped_log, "#2ecc71"),
    ]:
        if not os.path.exists(path):
            print(f"Warning: {path} not found, skipping.")
            continue
        df = pd.read_csv(path)
        if "timesteps" not in df.columns or "ep_rew_mean" not in df.columns:
            print(f"Warning: {path} missing required columns, skipping.")
            continue
        ax.plot(
            df["timesteps"],
            smooth(df["ep_rew_mean"]),
            label=label,
            color=color,
            linewidth=2,
        )

    ax.set_title("Learning Curve: Baseline vs Shaped Reward", fontsize=14)
    ax.set_xlabel("Timesteps", fontsize=12)
    ax.set_ylabel("Mean Reward", fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    print(f"Plot saved to {args.output}")


if __name__ == "__main__":
    main()
