import numpy as np


def termination_condition(env, state):
    env.stuck = env.stuck + 1 if np.linalg.norm(state.car.linear_velocity) < env.stuck_speed else 0
    reasons = dict(collision=env.collision_threshold is not None and state.car.impulse > env.collision_threshold,
                   stuck=env.stuck >= env.stuck_steps)
    env.termination_reasons = [name for name, hit in reasons.items() if hit]
    return bool(env.termination_reasons)


def truncation_condition(env, state):
    return env.steps >= env.max_steps
