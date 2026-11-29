from typing import NamedTuple

import numpy as np

from .physics_object import PhysicsObject


class Car(NamedTuple):
    physics: PhysicsObject
    impulse: float
    gear: float
    wheels: np.ndarray
    rpm: float

    @property
    def position(self):
        return self.physics.position

    @property
    def roll(self):
        return self.physics.roll

    @property
    def pitch(self):
        return self.physics.pitch

    @property
    def yaw(self):
        return self.physics.yaw

    @property
    def linear_velocity(self):
        return self.physics.linear_velocity

    @property
    def angular_velocity(self):
        return self.physics.angular_velocity
