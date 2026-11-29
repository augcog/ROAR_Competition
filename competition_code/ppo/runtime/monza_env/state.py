from typing import NamedTuple

from .car import Car
from .track import Track


class MonzaState(NamedTuple):
    car: Car
    track: Track
    tick_count: int
