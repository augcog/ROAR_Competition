from typing import NamedTuple

import numpy as np


class Track(NamedTuple):
    waypoints: np.ndarray
    rotations: np.ndarray
    half_widths: np.ndarray
    tangents: np.ndarray
    arc_lengths: np.ndarray
