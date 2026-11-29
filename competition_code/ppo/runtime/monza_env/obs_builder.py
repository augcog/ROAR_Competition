import numpy as np


def build_observation(env, state):
    car = state.car
    c, s = np.cos(car.yaw), np.sin(car.yaw)
    rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    velocity = rotation @ car.linear_velocity
    angular_velocity = rotation @ car.angular_velocity
    acceleration = rotation @ (car.linear_velocity - env.previous_velocity) / 0.05
    progress = env.shared_info["course_progress"]
    length = env.progress_arc[-1]
    distances = (progress + np.linspace(0, 6 * np.linalg.norm(car.linear_velocity), 60)) % length
    indices = np.searchsorted(env.progress_arc, distances, side="right") - 1
    fractions = (distances - env.progress_arc[indices]) / env.segment_lengths[indices]
    points = env.course_points[indices] + fractions[:, None, None] * (env.course_points[(indices + 1) % len(env.points)] - env.course_points[indices])
    relative = (points - car.position) @ rotation.T
    tangent = env.tangents[indices[0]]
    heading = (car.yaw - np.arctan2(tangent[1], tangent[0]) + np.pi) % (2 * np.pi) - np.pi
    next_point = env.points[(indices[0] + 1) % len(env.points)]
    inclination = np.arctan2(next_point[2] - env.points[indices[0], 2], env.segment_lengths[indices[0]])
    angle = 2 * np.pi * progress / length
    return np.concatenate((velocity, angular_velocity, acceleration, (np.sin(angle), np.cos(angle), inclination, heading),
                           env.previous_control, (float(car.impulse > 0),), relative.ravel())).astype(np.float32)
