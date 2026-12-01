"""Shared football shot geometry."""

import numpy as np

PITCH_LENGTH = 105
PITCH_WIDTH = 68
GOAL_WIDTH = 7.32


def shot_geometry(x, y):
    """
    Calculate shot distance and angle.

    Parameters
    ----------
    x, y : float
        Normalized pitch coordinates between 0 and 1.

    Returns
    -------
    distance : float
        Distance to goal center in meters.
    angle : float
        Shooting angle in degrees.
    """

    x = float(x)
    y = float(y)

    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError("Coordinates must be between 0 and 1")

    dx = PITCH_LENGTH * (1 - x)
    dy = PITCH_WIDTH * (y - 0.5)

    distance = np.hypot(dx, dy)

    left_vector = np.array([
        dx,
        -GOAL_WIDTH / 2 - dy
    ])

    right_vector = np.array([
        dx,
        GOAL_WIDTH / 2 - dy
    ])

    denominator = (
        np.linalg.norm(left_vector)
        * np.linalg.norm(right_vector)
    )

    if denominator == 0:
        raise ValueError("Angle undefined at goalpost")

    cosine = np.clip(
        np.dot(left_vector, right_vector) / denominator,
        -1,
        1
    )

    angle = np.degrees(np.arccos(cosine))

    return float(distance), float(angle)