import numpy as np


def parse_action(env, action):
    steer, throttle, brake, reverse, hand_brake = np.clip(action, env.action_space.low, env.action_space.high).tolist()
    return steer, throttle, brake, reverse >= 0.5, hand_brake >= 0.5
