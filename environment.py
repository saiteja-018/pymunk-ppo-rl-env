"""
Double Inverted Pendulum Environment using pymunk and pygame.

A cart on a horizontal track supports two poles linked end-to-end.
The agent applies a horizontal force to the cart and must keep both
poles balanced upright.
"""

import math
import os
import numpy as np
import pymunk
import pymunk.pygame_util
import gymnasium as gym
from gymnasium import spaces

# Allow headless operation when no display is available
_HEADLESS = os.environ.get("SDL_VIDEODRIVER") == "dummy"

if not _HEADLESS:
    try:
        import pygame
    except ImportError:
        pygame = None
else:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame


# ── physics constants ────────────────────────────────────────────────
GRAVITY = (0, -900)
DT = 1.0 / 60.0
SUBSTEPS = 4          # sub-steps per env step for stability

SCREEN_W, SCREEN_H = 800, 600
CART_Y = 150          # y position of the track (pymunk coords, origin bottom-left)
TRACK_HALF = 350      # half-length of the track in pixels

# cart
CART_MASS = 5.0
CART_W, CART_H = 60, 30

# poles
POLE1_LENGTH = 120
POLE2_LENGTH = 100
POLE1_MASS = 1.0
POLE2_MASS = 0.8
POLE_THICKNESS = 6

FORCE_MAG = 1500.0    # max force applied to cart

# termination thresholds
MAX_ANGLE = math.radians(60)     # 60 degrees from upright
MAX_CART_X = TRACK_HALF - 10     # cart position limit


class DoublePendulumEnv(gym.Env):
    """Custom Gymnasium environment: double inverted pendulum on a cart."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, reward_type: str = "shaped", render_mode: str | None = None):
        super().__init__()

        self.reward_type = reward_type
        self.render_mode = render_mode

        # ── spaces ───────────────────────────────────────────────────
        # obs: [cart_x, cart_vx, theta1, omega1, theta2, omega2]
        high = np.array(
            [TRACK_HALF, 500.0, math.pi, 50.0, math.pi, 50.0],
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)
        self.action_space = spaces.Box(
            low=np.float32(-1.0), high=np.float32(1.0),
            shape=(1,), dtype=np.float32,
        )

        # ── pygame / rendering ───────────────────────────────────────
        self._screen = None
        self._clock = None
        self._draw_options = None
        self._pygame_initialised = False

        # ── pymunk ───────────────────────────────────────────────────
        self.space: pymunk.Space | None = None
        self.cart_body: pymunk.Body | None = None
        self.pole1_body: pymunk.Body | None = None
        self.pole2_body: pymunk.Body | None = None

        self._step_count = 0
        self.reset()

    # ─────────────────────────────── reset ────────────────────────────
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        # rebuild the whole space from scratch
        self.space = pymunk.Space()
        self.space.gravity = GRAVITY

        # ── static track (groove) ────────────────────────────────────
        static_body = self.space.static_body

        # ── cart ─────────────────────────────────────────────────────
        cart_moment = pymunk.moment_for_box(CART_MASS, (CART_W, CART_H))
        self.cart_body = pymunk.Body(CART_MASS, cart_moment)
        self.cart_body.position = (SCREEN_W / 2, CART_Y)
        cart_shape = pymunk.Poly.create_box(self.cart_body, (CART_W, CART_H))
        cart_shape.friction = 0.5
        cart_shape.color = (66, 135, 245, 255)   # blue
        self.space.add(self.cart_body, cart_shape)

        # constrain cart to horizontal track via GrooveJoint
        groove = pymunk.GrooveJoint(
            static_body, self.cart_body,
            (SCREEN_W / 2 - TRACK_HALF, CART_Y),  # groove start
            (SCREEN_W / 2 + TRACK_HALF, CART_Y),   # groove end
            (0, 0),                                  # anchor on cart
        )
        self.space.add(groove)

        # ── pole 1 ──────────────────────────────────────────────────
        p1_moment = pymunk.moment_for_segment(
            POLE1_MASS, (0, 0), (0, POLE1_LENGTH), POLE_THICKNESS
        )
        self.pole1_body = pymunk.Body(POLE1_MASS, p1_moment)
        self.pole1_body.position = (SCREEN_W / 2, CART_Y + CART_H / 2)
        p1_shape = pymunk.Segment(
            self.pole1_body, (0, 0), (0, POLE1_LENGTH), POLE_THICKNESS
        )
        p1_shape.friction = 0.3
        p1_shape.color = (245, 166, 66, 255)   # orange
        self.space.add(self.pole1_body, p1_shape)

        # pivot connecting cart top-center to pole1 base
        pivot1 = pymunk.PivotJoint(
            self.cart_body, self.pole1_body,
            (SCREEN_W / 2, CART_Y + CART_H / 2),
        )
        self.space.add(pivot1)

        # ── pole 2 ──────────────────────────────────────────────────
        p2_moment = pymunk.moment_for_segment(
            POLE2_MASS, (0, 0), (0, POLE2_LENGTH), POLE_THICKNESS
        )
        self.pole2_body = pymunk.Body(POLE2_MASS, p2_moment)
        self.pole2_body.position = (
            SCREEN_W / 2,
            CART_Y + CART_H / 2 + POLE1_LENGTH,
        )
        p2_shape = pymunk.Segment(
            self.pole2_body, (0, 0), (0, POLE2_LENGTH), POLE_THICKNESS
        )
        p2_shape.friction = 0.3
        p2_shape.color = (66, 245, 114, 255)   # green
        self.space.add(self.pole2_body, p2_shape)

        # pivot connecting pole1 tip to pole2 base
        pivot2 = pymunk.PivotJoint(
            self.pole1_body, self.pole2_body,
            (SCREEN_W / 2, CART_Y + CART_H / 2 + POLE1_LENGTH),
        )
        self.space.add(pivot2)

        # add small random perturbation so the system isn't trivially balanced
        if self.np_random is not None:
            nudge = self.np_random.uniform(-0.05, 0.05)
        else:
            nudge = np.random.uniform(-0.05, 0.05)
        self.pole1_body.angle = nudge
        self.pole2_body.angle = nudge * 0.5

        self._step_count = 0
        obs = self._get_obs()
        return obs, {}

    # ──────────────────────────────── step ────────────────────────────
    def step(self, action):
        action_val = float(np.clip(action[0], -1.0, 1.0))
        force = action_val * FORCE_MAG

        # apply horizontal force to cart
        self.cart_body.apply_force_at_local_point((force, 0), (0, 0))

        # advance physics
        sub_dt = DT / SUBSTEPS
        for _ in range(SUBSTEPS):
            self.space.step(sub_dt)

        self._step_count += 1

        obs = self._get_obs()
        reward = self._compute_reward(obs, action_val)
        terminated = self._check_terminated(obs)
        truncated = self._step_count >= 1000   # episode length cap

        return obs, reward, terminated, truncated, {}

    # ─────────────────────────── observation ──────────────────────────
    def _get_obs(self) -> np.ndarray:
        # cart position relative to center of screen
        cart_x = self.cart_body.position.x - SCREEN_W / 2
        cart_vx = self.cart_body.velocity.x

        theta1 = self.pole1_body.angle       # radians, 0 = upright
        omega1 = self.pole1_body.angular_velocity

        theta2 = self.pole2_body.angle
        omega2 = self.pole2_body.angular_velocity

        return np.array(
            [cart_x, cart_vx, theta1, omega1, theta2, omega2],
            dtype=np.float32,
        )

    # ──────────────────────────── reward ──────────────────────────────
    def _compute_reward(self, obs: np.ndarray, action_val: float) -> float:
        cart_x, cart_vx, theta1, omega1, theta2, omega2 = obs

        # baseline: reward being upright  (max = 2.0 when both angles == 0)
        upright = math.cos(theta1) + math.cos(theta2)

        if self.reward_type == "baseline":
            return float(upright)

        # shaped reward: upright + shaping penalties
        center_penalty = -abs(cart_x / TRACK_HALF) * 0.3
        angular_vel_penalty = -(abs(omega1) + abs(omega2)) * 0.01
        action_penalty = -(action_val ** 2) * 0.005
        cart_vel_penalty = -abs(cart_vx) * 0.001

        reward = upright + center_penalty + angular_vel_penalty + action_penalty + cart_vel_penalty
        return float(reward)

    # ──────────────────────── termination check ───────────────────────
    def _check_terminated(self, obs: np.ndarray) -> bool:
        cart_x = obs[0]
        theta1 = obs[2]
        theta2 = obs[4]

        if abs(theta1) > MAX_ANGLE:
            return True
        if abs(theta2) > MAX_ANGLE:
            return True
        if abs(cart_x) > MAX_CART_X:
            return True
        return False

    # ──────────────────────────── render ──────────────────────────────
    def render(self, mode: str | None = None):
        render_mode = mode or self.render_mode
        if render_mode is None:
            return None

        if not self._pygame_initialised:
            pygame.init()
            if render_mode == "human":
                self._screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
                pygame.display.set_caption("Double Inverted Pendulum")
            else:
                self._screen = pygame.Surface((SCREEN_W, SCREEN_H))
            self._clock = pygame.time.Clock()
            self._draw_options = pymunk.pygame_util.DrawOptions(self._screen)
            self._pygame_initialised = True

        # handle pygame events to stay responsive
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return None

        self._screen.fill((240, 240, 240))

        # draw track
        track_y_screen = SCREEN_H - CART_Y         # flip y for pygame
        pygame.draw.line(
            self._screen, (100, 100, 100),
            (SCREEN_W // 2 - TRACK_HALF, track_y_screen),
            (SCREEN_W // 2 + TRACK_HALF, track_y_screen),
            3,
        )

        # use pymunk's debug draw (flipping y)
        self._draw_options.flags = pymunk.SpaceDebugDrawOptions.DRAW_SHAPES
        self.space.debug_draw(self._draw_options)

        if render_mode == "human":
            pygame.display.flip()
            self._clock.tick(self.metadata["render_fps"])
        elif render_mode == "rgb_array":
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self._screen)), axes=(1, 0, 2)
            )

    def get_frame(self) -> np.ndarray:
        """Return an RGB numpy frame for GIF recording."""
        if not self._pygame_initialised:
            pygame.init()
            self._screen = pygame.Surface((SCREEN_W, SCREEN_H))
            self._clock = pygame.time.Clock()
            self._draw_options = pymunk.pygame_util.DrawOptions(self._screen)
            self._pygame_initialised = True

        self._screen.fill((240, 240, 240))

        track_y_screen = SCREEN_H - CART_Y
        pygame.draw.line(
            self._screen, (100, 100, 100),
            (SCREEN_W // 2 - TRACK_HALF, track_y_screen),
            (SCREEN_W // 2 + TRACK_HALF, track_y_screen),
            3,
        )
        self._draw_options.flags = pymunk.SpaceDebugDrawOptions.DRAW_SHAPES
        self.space.debug_draw(self._draw_options)

        return np.transpose(
            np.array(pygame.surfarray.pixels3d(self._screen)), axes=(1, 0, 2)
        )

    # ─────────────────────────── cleanup ──────────────────────────────
    def close(self):
        if self._pygame_initialised:
            pygame.quit()
            self._pygame_initialised = False
            self._screen = None
            self._clock = None
            self._draw_options = None
