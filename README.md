# Double Inverted Pendulum — PPO Reinforcement Learning

A physics-based RL environment where a PPO agent learns to balance two poles
stacked on a cart moving along a horizontal track.  Built from scratch with
**pymunk** (2-D physics), **pygame** (visualization) and **stable-baselines3**
(PPO training).

---

## Table of Contents

1. [Environment Design](#environment-design)
2. [Reward Function Design](#reward-function-design)
3. [How to Run](#how-to-run)
4. [Project Structure](#project-structure)
5. [Results](#results)

---

### Environment Design

The simulation is built entirely in **pymunk**.  The key physical components are:

| Component | pymunk type | Description |
|-----------|------------|-------------|
| **Cart** | `Body` + `Poly` box shape | Moves horizontally on a track. Mass = 5 kg. |
| **Track** | `GrooveJoint` on the static body | Constrains the cart to a fixed horizontal line. |
| **Pole 1** | `Body` + `Segment` (120 px) | Attached to the top of the cart via a `PivotJoint`. Mass = 1 kg. |
| **Pole 2** | `Body` + `Segment` (100 px) | Attached to the tip of Pole 1 via a `PivotJoint`. Mass = 0.8 kg. |

**Observation space** — 6-dimensional continuous vector:

| Index | Variable | Description |
|-------|----------|-------------|
| 0 | `cart_x` | Cart position relative to track centre |
| 1 | `cart_vx` | Cart horizontal velocity |
| 2 | `theta1` | Pole 1 angle from upright (radians) |
| 3 | `omega1` | Pole 1 angular velocity |
| 4 | `theta2` | Pole 2 angle from upright (radians) |
| 5 | `omega2` | Pole 2 angular velocity |

**Action space** — 1-dimensional continuous `[-1, 1]`, scaled internally to
a horizontal force of magnitude up to 1500 N applied to the cart.

**Episode termination** occurs when either pole exceeds ±60° from upright or
the cart reaches the end of the track (±340 px).  Episodes are also truncated
after 1000 steps.

Physics is advanced with 4 sub-steps per environment step at a base rate of
60 Hz for numerical stability.

---

### Reward Function Design

Two reward functions are implemented, selected via `reward_type` at
construction time.

#### Baseline reward (`reward_type='baseline'`)

$$R_t = \cos(\theta_1) + \cos(\theta_2)$$

- Maximum value **2.0** when both poles are perfectly upright.
- Decreases smoothly as poles deviate from vertical.
- Provides no guidance about cart position or movement smoothness.

#### Shaped reward (`reward_type='shaped'`)

$$R_t = \underbrace{\cos(\theta_1) + \cos(\theta_2)}_{\text{upright bonus}}
      \underbrace{- 0.3 \cdot \frac{|x|}{x_{\max}}}_{\text{centre penalty}}
      \underbrace{- 0.01 \cdot (|\omega_1| + |\omega_2|)}_{\text{angular velocity penalty}}
      \underbrace{- 0.005 \cdot a^2}_{\text{action penalty}}
      \underbrace{- 0.001 \cdot |v_x|}_{\text{cart velocity penalty}}$$

| Term | Purpose | Weight rationale |
|------|---------|-----------------|
| **Upright bonus** | Core objective — keep both poles vertical | Dominant term (max 2.0) |
| **Centre penalty** | Discourages the cart from drifting to track edges | Normalised by track half-length; weight 0.3 keeps it secondary |
| **Angular velocity penalty** | Encourages smooth, stable control rather than oscillation | Small weight (0.01) to avoid suppressing corrective motions |
| **Action penalty** | Energy efficiency — discourages excessive force | Squared term (0.005) penalises large forces more than small ones |
| **Cart velocity penalty** | Encourages the cart to remain stationary when balanced | Very small (0.001) to not conflict with necessary corrective movements |

The shaped reward provides denser, more informative feedback which accelerates
learning compared to the baseline.

---

### How to Run

#### Prerequisites

- **Docker** and **Docker Compose** installed
- (Optional) An X server for GUI rendering (e.g. VcXsrv on Windows, XQuartz on macOS)

#### 1. Build the Docker image

```bash
docker-compose build
```

#### 2. Train an agent

```bash
# Shaped reward (default)
docker-compose run train

# Baseline reward
docker-compose run train-baseline

# Custom parameters
docker-compose run app python train.py --timesteps 500000 --reward_type shaped --save_path models/ppo_shaped_500k.zip
```

Training logs are written to `logs/training_<reward_type>.csv`.

#### 3. Evaluate a trained agent

```bash
docker-compose run evaluate

# Or manually
docker-compose run app python evaluate.py --model_path models/ppo_model.zip --episodes 5
```

#### 4. Record GIFs

```bash
docker-compose run app python evaluate.py \
    --model_path models/ppo_model.zip \
    --record --headless \
    --gif_path media/agent_final.gif
```

#### 5. Generate reward comparison plot

```bash
docker-compose run plot
# Outputs reward_comparison.png in the project root
```

Tip: Run `python generate_assets.py` to execute the full training/evaluation/plot pipeline end-to-end.

#### Running locally (without Docker)

```bash
pip install -r requirements.txt

# Train
python train.py --timesteps 200000 --reward_type shaped --save_path models/ppo_shaped.zip

# Evaluate
python evaluate.py --model_path models/ppo_shaped.zip

# Plot
python plot_rewards.py
```

---

### Project Structure

```
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── environment.py          # DoublePendulumEnv (pymunk + gymnasium)
├── train.py                # PPO training script
├── evaluate.py             # Evaluation & GIF recording
├── plot_rewards.py         # Learning curve plotter
├── generate_assets.py      # Helper to generate GIFs & plots
├── reward_comparison.png   # Baseline vs shaped learning curves
├── models/                 # Saved model checkpoints
├── logs/                   # Training CSV logs
└── media/                  # GIF recordings
    ├── agent_initial.gif
    └── agent_final.gif
```

---

### Results

#### Learning Curves

![Reward Comparison](reward_comparison.png)

The shaped reward function produces faster and more stable learning compared
to the baseline, reaching higher mean rewards in fewer timesteps.

#### Agent Performance

| Early training (< 50 k steps) | Fully trained |
|:------------------------------:|:-------------:|
| ![Initial](media/agent_initial.gif) | ![Final](media/agent_final.gif) |

The early agent fails to keep the poles balanced for more than a few steps,
while the fully trained agent maintains balance for the entire episode.
