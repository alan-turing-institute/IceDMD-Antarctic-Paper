"""
Small common operations.

Each function has a name that says what it returns, uses only its arguments, and
calls no other function in this module.

- `clip_concentration`: limit concentration to the physical range [0, 1]
- `to_space_time`: masked cells of a (time, x, y) field as a (space, time) array
- `to_grid`: a (space, time) array of masked cells back onto the (time, x, y) grid
"""

import numpy as np


def clip_concentration(concentration):
    """Concentration limited to the physical range [0, 1].

    :param concentration: Array of concentrations (fractions).
    :return: Array of the same shape, clipped to [0, 1].
    """
    return np.clip(concentration, 0.0, 1.0)


def to_space_time(field, mask):
    """The masked cells of a (time, x, y) field as a (space, time) array.

    Cells are ordered as numpy orders `field[:, mask]` (row-major over x, y).

    :param field: Array with dims (time, x, y).
    :param mask: Boolean array with dims (x, y).
    :return: Array with dims (n_masked_cells, time).
    """
    return np.asarray(field)[:, np.asarray(mask)].T


def to_grid(values, mask, fill_value=0.0):
    """A (space, time) array of masked cells back onto the (time, x, y) grid.

    :param values: Array with dims (n_masked_cells, time), cells ordered as in
        `to_space_time`.
    :param mask: Boolean array with dims (x, y).
    :param fill_value: Value outside the mask.
    :return: Array with dims (time, x, y).
    """
    mask = np.asarray(mask)
    grid = np.full((values.shape[1],) + mask.shape, fill_value, dtype=values.dtype)
    grid[:, mask] = values.T
    return grid
