import numpy as np

SPEED_REWARD_SCALE = 0.01


def get_reward(env, state, terminated, truncated):
    length = env.progress_arc[-1]
    progress = (env.shared_info["course_progress"] - env.previous_progress + length / 2) % length - length / 2
    speed = np.linalg.norm(state.car.linear_velocity)
    return progress + SPEED_REWARD_SCALE * speed
