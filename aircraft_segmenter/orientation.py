"""Orientation and angle utilities for aircraft."""

from math import atan2, degrees
from typing import Sequence


def heading_degrees(
    nose: Sequence[float],
    tail: Sequence[float],
) -> float:
    """Return aircraft heading in degrees: 0 is up, clockwise is positive."""
    dx = float(nose[0]) - float(tail[0])
    dy = float(nose[1]) - float(tail[1])

    if dx == 0 and dy == 0:
        raise ValueError("Nose and tail must be different points.")

    return degrees(atan2(dx, -dy)) % 360.0