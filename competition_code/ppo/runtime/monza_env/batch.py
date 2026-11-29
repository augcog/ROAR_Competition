from typing import NamedTuple

import numpy as np

from RoarSim import SimBatch

from .env import MonzaEnv
from .reward_function import SPEED_REWARD_SCALE


class TrainingStep(NamedTuple):
    timeout_obs: np.ndarray
    crashed: np.ndarray
    completed: np.ndarray
    speed_sum: float
    speed_samples: int
    completion_times_seconds: np.ndarray


def project_segments(position, segments, starts, vectors, length_squared, progress_arc, segment_lengths):
    count, width = segments.shape
    nearest, segment = np.empty(count, np.int64), np.empty(count, np.int64)
    progress, best = np.empty(count), np.empty(count)
    for c in range(count):
        best[c], nearest[c], fraction = np.inf, 0, 0.0
        for k in range(width):
            i = segments[c, k]
            ox, oy = position[c, 0] - starts[i, 0], position[c, 1] - starts[i, 1]
            vx, vy = vectors[i, 0], vectors[i, 1]
            f = min(max((ox * vx + oy * vy) / length_squared[i], 0.0), 1.0)
            rx, ry = ox - f * vx, oy - f * vy
            d = rx * rx + ry * ry
            if d < best[c]:
                best[c], nearest[c], fraction = d, k, f
        segment[c] = segments[c, nearest[c]]
        progress[c] = (progress_arc[segment[c]] + fraction * segment_lengths[segment[c]]) % progress_arc[-1]
    return nearest, segment, progress, best


def course_ahead(position, speed, progress, distance_scale, progress_arc, segment_lengths, course_points, course_delta):
    count, ahead, lanes = len(progress), len(distance_scale), course_points.shape[1]
    length = progress_arc[-1]
    offsets = np.empty((count, ahead * lanes, 3))
    first = np.empty(count, np.int64)
    for c in range(count):
        for j in range(ahead):
            distance = (progress[c] + (6 * speed[c]) * distance_scale[j]) % length
            i = np.searchsorted(progress_arc, distance, side="right") - 1
            if j == 0:
                first[c] = i
            fraction = (distance - progress_arc[i]) / segment_lengths[i]
            for lane in range(lanes):
                for k in range(3):
                    offsets[c, j * lanes + lane, k] = course_points[i, lane, k] + fraction * course_delta[i, lane, k] - position[c, k]
    return offsets, first


RAYS = 13
FRAME_SECONDS = 0.05
RAY_RANGE = 200.0
RAY_WINDOW = 256
CURVATURE_SAMPLES = 10
CURVATURE_INTERVAL = 0.2


def centerline_curvature(points):
    previous, following = np.roll(points, 1, axis=0), np.roll(points, -1, axis=0)
    a, b = points - previous, following - points
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    lengths = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) * np.linalg.norm(following - previous, axis=1)
    return 2 * cross / lengths


class BatchMonzaEnv:
    def __init__(self, count, workers, seed, *, env=None, features="sophy", simulator=SimBatch):
        self.env = env = MonzaEnv(random_start=True) if env is None else env
        self.features = features
        self.observation_space = env.observation_space
        if features != "sophy":
            from gymnasium.spaces import Box

            width = (env.observation_space.shape[0] + 8 if features == "sophy-tires"
                     else 3 + 3 + 1 + RAYS + 1 + 1 + CURVATURE_SAMPLES)
            self.observation_space = Box(-np.inf, np.inf, (width,), np.float32)
        self.edges = np.ascontiguousarray(env.course_points[:, [0, 2], :2].transpose(1, 0, 2), dtype=np.float64)
        self.curvature = centerline_curvature(env.points[:, :2].astype(np.float64))
        self.curvature_times = CURVATURE_INTERVAL * np.arange(1, CURVATURE_SAMPLES + 1)
        self.indices = np.arange(count)
        self.rngs = [np.random.default_rng(np.random.default_rng(seed + i).integers(2**32)) for i in range(count)]
        self.steps = np.zeros(count, dtype=np.int64)
        self.stuck = np.zeros_like(self.steps)
        self.segments = np.zeros_like(self.steps)
        self.progress = np.zeros(count)
        self.lap_distance = np.zeros_like(self.progress)
        self.velocity = np.zeros((count, 3))
        self.track_segments = np.arange(len(env.points))
        self.local_segments = (self.track_segments[:, None] + np.arange(-16, 17)) % len(env.points)
        self.segment_starts = env.points[:, :2].astype(np.float64)
        self.segment_vectors = env.segment_vectors.astype(np.float64)
        self.length_squared = (env.segment_lengths**2).astype(np.float64)
        self.course_delta = np.roll(env.course_points, -1, axis=0) - env.course_points
        self.distance_scale = np.linspace(0, 1, 60)
        self.sim = simulator(env.paths, count, workers)

    def project(self, position, segments):
        env = self.env
        segments = np.broadcast_to(segments, (len(position), segments.shape[-1]))
        return project_segments(position, segments, self.segment_starts, self.segment_vectors, self.length_squared,
                                env.progress_arc, env.segment_lengths)

    def observe(self, *features):
        if self.features == "sophy-tires":
            return np.column_stack((self.observe_sophy(*features[:-1]), features[-1]))
        return self.observe_sophy(*features) if self.features == "sophy" else self.observe_fuchs(*features)

    def observe_fuchs(self, position, yaw, velocity, angular, speed, hit, previous_velocity, progress, controls):
        env = self.env
        length = env.progress_arc[-1]
        c, s = np.cos(yaw), np.sin(yaw)
        body = lambda value: np.column_stack((c * value[:, 0] + s * value[:, 1], c * value[:, 1] - s * value[:, 0], value[:, 2]))
        segment = np.searchsorted(env.progress_arc, progress % length, side="right") - 1
        heading = (yaw - np.arctan2(env.tangents[segment, 1], env.tangents[segment, 0]) + np.pi) % (2 * np.pi) - np.pi
        rays = self.sim.rangefinders(np.column_stack((position[:, :2], yaw)), segment, self.edges, RAY_WINDOW, RAYS, RAY_RANGE)
        ahead = (progress[:, None] + speed[:, None] * self.curvature_times) % length
        curvature = np.interp(ahead, env.progress_arc[:-1], self.curvature, period=length)
        return np.column_stack((body(velocity), body(velocity - previous_velocity) / 0.05, heading, rays,
                                controls[:, 0], hit, curvature)).astype(np.float32)

    def observe_sophy(self, position, yaw, velocity, angular, speed, hit, previous_velocity, progress, controls):
        env = self.env
        count = len(progress)
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.zeros((count, 3, 3))
        rotation[:, 0, 0] = rotation[:, 1, 1] = c
        rotation[:, 0, 1], rotation[:, 1, 0], rotation[:, 2, 2] = s, -s, 1
        length = env.progress_arc[-1]
        offsets, first = course_ahead(position, speed, progress, self.distance_scale, env.progress_arc,
                                      env.segment_lengths, env.course_points, self.course_delta)
        relative = offsets @ rotation.transpose(0, 2, 1)
        tangent = env.tangents[first]
        heading = (yaw - np.arctan2(tangent[:, 1], tangent[:, 0]) + np.pi) % (2 * np.pi) - np.pi
        inclination = np.arctan2(env.points[(first + 1) % len(env.points), 2] - env.points[first, 2],
                                 env.segment_lengths[first])
        angle = 2 * np.pi * progress / length
        velocity_body, angular_body, acceleration = ((rotation @ value[..., None])[..., 0]
                                                     for value in (velocity, angular, velocity - previous_velocity))
        return np.column_stack((velocity_body, angular_body, acceleration / 0.05, np.sin(angle), np.cos(angle),
                                inclination, heading, controls[:, :3], hit, relative.reshape(count, -1))).astype(np.float32)

    @staticmethod
    def read(states):
        position = states[:, :3].astype(np.float64)
        velocity = states[:, 6:9].astype(np.float64)
        position[:, 1] *= -1
        velocity[:, 1] *= -1
        yaw = np.deg2rad(-states[:, 4].astype(np.float64))
        angular = states[:, 13:16].astype(np.float64) * (-1, 1, -1)
        speed = np.linalg.norm(velocity, axis=1)
        impulse = np.linalg.norm(states[:, 9:12].astype(np.float64), axis=1)
        return position, yaw, velocity, angular, speed, impulse

    def reset(self, indices=None, *, competition_spawn=False):
        env = self.env
        indices = self.indices if indices is None else indices
        waypoints = (np.zeros(len(indices), dtype=np.intp) if competition_spawn else
                     np.fromiter((self.rngs[i].integers(len(env.points)) for i in indices), dtype=np.intp, count=len(indices)))
        locations = env.points[waypoints].astype(np.float64)
        locations[:, 1] *= -1
        locations[:, 2] += 1.0 if competition_spawn else env.spawn_height
        roll, pitch, yaw = env.rotations[waypoints].astype(np.float64).T
        rotations = np.rad2deg(np.column_stack((-pitch, -yaw, roll)))
        velocities = env.start_speed * np.column_stack((np.cos(yaw), -np.sin(yaw), np.zeros(len(indices))))
        states = self.sim.spawn(indices, locations, rotations, velocities, env.settle_steps)
        position, yaw, velocity, angular, speed, impulse = self.read(states)
        _, segment, progress, _ = self.project(position, self.track_segments)
        self.steps[indices] = self.stuck[indices] = 0
        self.lap_distance[indices] = 0
        self.segments[indices], self.progress[indices], self.velocity[indices] = segment, progress, velocity
        features = (position, yaw, velocity, angular, speed, impulse > 0, velocity, progress,
                    np.zeros((len(indices), 3)))
        return self.observe(*self.with_tires(indices, features))

    def with_tires(self, indices, features):
        return (*features, self.sim.tire_state(indices)) if self.features == "sophy-tires" else features

    def advance(self, indices, controls):
        env = self.env
        states = self.sim.step_batch(indices, controls)
        position, yaw, velocity, angular, speed, impulse = self.read(states)
        nearest, segment, progress, distance = self.project(position, self.local_segments[self.segments[indices]])
        valid = (nearest != 0) & (nearest != 32) & (distance <= (env.half_widths[segment].astype(np.float64) + 10)**2)
        previous_progress, previous_velocity = self.progress[indices], self.velocity[indices]
        progress = np.where(valid, progress, previous_progress)
        hit = impulse > 0
        length = env.progress_arc[-1]
        delta = (progress - previous_progress + length / 2) % length - length / 2
        self.lap_distance[indices] += delta
        reward = delta + SPEED_REWARD_SCALE * speed
        self.steps[indices] += 1
        stuck = np.where(speed < env.stuck_speed, self.stuck[indices] + 1, 0)
        self.stuck[indices] = stuck
        crashed = impulse > env.collision_threshold if env.collision_threshold is not None else np.zeros_like(hit)
        completed = (self.lap_distance[indices] >= 3 * length) & ~crashed
        done = (stuck >= env.stuck_steps) & ~crashed & ~completed
        truncated = crashed | completed | ((self.steps[indices] >= env.max_steps) & ~done)
        self.segments[indices] = np.where(valid, segment, self.segments[indices])
        self.progress[indices], self.velocity[indices] = progress, velocity
        features = (position, yaw, velocity, angular, speed, hit, previous_velocity, progress, controls)
        return reward, done, truncated, crashed, completed, self.with_tires(indices, features)

    def step(self, span, actions, *, training=False, competition_spawn=False):
        indices = self.indices[span]
        steer, drive = np.clip(actions, -1, 1).T
        controls = np.zeros((len(indices), 5), dtype=np.float32)
        controls[:, 0], controls[:, 1], controls[:, 2] = steer, np.maximum(drive, 0), np.maximum(-drive, 0)
        reward, done, truncated, crashed, completed, features = self.advance(indices, controls)
        ended = done | truncated
        active = np.flatnonzero(~ended) if ended.any() else slice(None)
        observations = np.empty((len(indices), *self.observation_space.shape), dtype=np.float32)
        if training:
            speed_sum, speed_samples = features[4].sum(), len(indices)
            timeouts = truncated & ~crashed
            if timeouts.any():
                observations[timeouts] = self.observe(*(value[timeouts] for value in features))
        if not ended.all():
            next_reward, next_done, next_truncated, next_crashed, next_completed, features = self.advance(indices[active], controls[active])
            reward[active] += next_reward
            done[active], truncated[active] = next_done, next_truncated
            crashed[active], completed[active] = next_crashed, next_completed
            if training:
                speed_sum += features[4].sum()
                speed_samples += len(next_reward)
            observed = ~(next_done | (next_crashed if training else next_truncated))
            if observed.all():
                observations[active] = self.observe(*features)
            elif observed.any():
                active = self.indices[:len(indices)] if isinstance(active, slice) else active
                observations[active[observed]] = self.observe(*(value[observed] for value in features))
        ended = done | truncated
        if training:
            info = TrainingStep(observations[truncated & ~crashed], crashed, completed, speed_sum, speed_samples,
                                self.steps[indices[completed]] * FRAME_SECONDS)
        if ended.any():
            observations[ended] = self.reset(indices[ended], competition_spawn=competition_spawn)
        if training:
            return observations, reward, done, truncated, info
        return observations, reward, done, truncated

    def close(self):
        self.sim.close()
