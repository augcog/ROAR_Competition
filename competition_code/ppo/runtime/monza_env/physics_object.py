from typing import NamedTuple

import numpy as np


class PhysicsObject(NamedTuple):
    position: np.ndarray
    roll: float
    pitch: float
    yaw: float
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray
