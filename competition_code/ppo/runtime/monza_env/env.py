import math
import os
import platform
import sys

import gymnasium as gym
import numpy as np

from RoarSim import Sim

from .action_parser import parse_action
from .car import Car
from .done_conditions import termination_condition, truncation_condition
from .obs_builder import build_observation
from .physics_object import PhysicsObject
from .reward_function import get_reward
from .state import MonzaState
from .state_mutator import mutate_state
from .track import Track

data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "RoarSim", "data")
waypoints_path = os.path.join(data, "Monza.npz")
lookahead_m = np.array([5.0, 10.0, 20.0, 40.0, 80.0])


def default_paths(run=0):
    if sys.platform not in ("darwin", "linux") or platform.machine().lower() not in ("x86_64", "amd64"):
        raise RuntimeError("RoarSim requires x86-64 Python on macOS or Linux; Apple Silicon requires x86-64 Python under Rosetta")
    native = os.path.join(data, sys.platform)
    return (os.path.join(native, "libroarsim.dylib" if sys.platform == "darwin" else "libroarsim.so"),
            os.path.join(native, "track.bin"),
            os.path.join(data, f"setup_{run}.bin"),
            os.path.join(data, f"friction_{run}.txt"),
            os.path.join(data, f"spawn_{run}.bin"))


def roar_state(state, track, tick_count):
    x, y, z, pitch, yaw, roll, vx, vy, vz, ix, iy, iz, gear, wx, wy, wz, *wheels, engine = state
    return MonzaState(Car(PhysicsObject(position=np.array([x, -y, z]), roll=math.radians(roll), pitch=math.radians(-pitch),
                                       yaw=math.radians(-yaw), linear_velocity=np.array([vx, -vy, vz]),
                                       angular_velocity=np.array([-wx, wy, -wz])),
                          impulse=math.dist((ix, iy, iz), (0, 0, 0)), gear=gear, wheels=np.array(wheels),
                          rpm=engine * 30 / math.pi), track, tick_count)


def to_body(vector, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * vector[0] + s * vector[1], -s * vector[0] + c * vector[1]])


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def arc_lengths(points):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])


class MonzaEnv(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (557,), np.float32)
    action_space = gym.spaces.Box(np.array([-1, 0, 0, 0, 0], np.float32), np.ones(5, np.float32))

    def __init__(self, paths=None, random_start=False, start_speed=0.0, spawn_height=0.5, settle_steps=20,
                 max_steps=20000, collision_threshold=10.0,
                 stuck_speed=0.5, stuck_steps=100, *, state_mutator=mutate_state, obs_builder=build_observation,
                 action_parser=parse_action, reward_fn=get_reward, termination_cond=termination_condition,
                 truncation_cond=truncation_condition, renderer=None, observation_space=None, action_space=None):
        self.renderer = renderer
        self.state_mutator, self.obs_builder, self.action_parser = state_mutator, obs_builder, action_parser
        self.reward_fn, self.termination_cond, self.truncation_cond = reward_fn, termination_cond, truncation_cond
        self.observation_space = observation_space if observation_space is not None else type(self).observation_space
        self.action_space = action_space if action_space is not None else type(self).action_space
        self.paths = paths or default_paths()
        self.random_start, self.start_speed = random_start, start_speed
        self.spawn_height, self.settle_steps, self.max_steps = spawn_height, settle_steps, max_steps
        self.collision_threshold = collision_threshold
        self.stuck_speed, self.stuck_steps = stuck_speed, stuck_steps
        track = np.load(waypoints_path)
        self.points, self.rotations, self.half_widths = track["locations"], track["rotations"], track["lane_widths"] / 2
        loop = np.vstack([self.points, self.points[:1]])
        self.tangents = np.diff(loop, axis=0)[:, :2] / np.linalg.norm(np.diff(loop, axis=0)[:, :2], axis=1)[:, None]
        self.loop_arc = arc_lengths(np.vstack([self.points, self.points]))
        self.segment_vectors = np.roll(self.points[:, :2], -1, axis=0) - self.points[:, :2]
        self.segment_lengths = np.linalg.norm(self.segment_vectors, axis=1)
        self.progress_arc = np.concatenate(([0.0], np.cumsum(self.segment_lengths)))
        normals = np.column_stack((-self.tangents[:, 1], self.tangents[:, 0]))
        edges = [self.points[:, :2] + sign * self.half_widths[:, None] * normals for sign in (-1, 1)]
        self.course_points = np.stack([np.column_stack((edge, self.points[:, 2])) for edge in (edges[1], self.points[:, :2], edges[0])], axis=1)
        self.track_data = Track(self.points, self.rotations, self.half_widths, self.tangents, self.loop_arc)
        self.sim = None
        self.progress_index = None
        self.progress_valid = True

    def spawn(self, waypoint, speed):
        roll, pitch, yaw = self.rotations[waypoint]
        x, y, z = self.points[waypoint]
        self.sim.spawn((x, -y, z + self.spawn_height), (-math.degrees(pitch), -math.degrees(yaw), math.degrees(roll)))
        self.settle()
        if speed:
            self.sim.set_linear_velocity((speed * math.cos(yaw), -speed * math.sin(yaw), 0.0))

    def settle(self):
        for _ in range(self.settle_steps):
            self.sim.frame(0.0, 0.0, 0.0)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.sim = self.sim or Sim(*self.paths)
        self.steps, self.stuck = 0, 0
        self.shared_info = {}
        self.progress_index = None
        self.state_mutator(self, options)
        state = roar_state(self.sim.state, self.track_data, 0)
        self.previous_velocity = state.car.linear_velocity.copy()
        self.previous_control = (0.0, 0.0, 0.0)
        self.previous_progress = self.course_progress(state)
        self.shared_info["course_progress"] = self.previous_progress
        if self.renderer is not None:
            self.renderer.reset(state)
        return self.observe(state)

    def course_progress(self, state):
        indices = np.arange(len(self.points)) if self.progress_index is None else (self.progress_index + np.arange(-16, 17)) % len(self.points)
        offsets = state.car.position[:2] - self.points[indices, :2]
        vectors = self.segment_vectors[indices]
        fractions = np.clip(np.sum(offsets * vectors, axis=1) / self.segment_lengths[indices]**2, 0, 1)
        residuals = offsets - fractions[:, None] * vectors
        distances = np.sum(residuals**2, axis=1)
        nearest = int(np.argmin(distances))
        if self.progress_index is not None and (nearest in (0, len(indices) - 1) or distances[nearest] > (self.half_widths[indices[nearest]] + 10)**2):
            self.progress_valid = False
            return self.previous_progress
        self.progress_valid = True
        self.progress_index = int(indices[nearest])
        return (self.progress_arc[self.progress_index] + fractions[nearest] * self.segment_lengths[self.progress_index]) % self.progress_arc[-1]

    def track_position(self, state):
        nearest = int(np.argmin(np.linalg.norm(self.points - state.car.position, axis=1)))
        tangent = self.tangents[nearest]
        offset = state.car.position[:2] - self.points[nearest, :2]
        return nearest, float(tangent[0] * offset[1] - tangent[1] * offset[0])

    def features(self, state):
        nearest, lateral = self.track_position(state)
        tangent = self.tangents[nearest]
        ahead = np.searchsorted(self.loop_arc, self.loop_arc[nearest] + lookahead_m) % len(self.points)
        relative = [to_body(self.points[index, :2] - state.car.position[:2], state.car.yaw) for index in ahead]
        return dict(lateral=lateral, half_width=float(self.half_widths[nearest]),
                    heading_error=wrap(state.car.yaw - math.atan2(tangent[1], tangent[0])),
                    along=float(state.car.linear_velocity[:2] @ tangent), lookahead=np.concatenate(relative))

    def observe(self, state, observe=True):
        info = dict(impulse=state.car.impulse, speed=float(np.linalg.norm(state.car.linear_velocity)),
                    location=state.car.position, state=state)
        return self.obs_builder(self, state) if observe else None, info

    def step(self, action, observe=True):
        self.shared_info = {}
        control = self.action_parser(self, action)
        self.sim.frame(*control)
        state = roar_state(self.sim.state, self.track_data, self.steps + 1)
        self.steps += 1
        self.shared_info["course_progress"] = self.course_progress(state)
        self.termination_reasons = []
        terminated = bool(self.termination_cond(self, state))
        truncated = bool(self.truncation_cond(self, state))
        self.previous_control = control[:3]
        observation, info = self.observe(state, observe or terminated or truncated)
        info["termination"] = self.termination_reasons or (["termination"] if terminated else [])
        reward = float(self.reward_fn(self, state, terminated, truncated))
        self.previous_velocity = state.car.linear_velocity.copy()
        self.previous_progress = self.shared_info["course_progress"]
        if self.renderer is not None:
            self.renderer.publish(state, reward, terminated, truncated, info["termination"], control)
        return observation, reward, terminated, truncated, info

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.sim:
            self.sim.close()
            self.sim = None
