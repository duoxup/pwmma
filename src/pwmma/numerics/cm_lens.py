"""Common electric-field basis for a flush joint of two overlapping circular guides."""

from math import atan2, ceil, hypot, pi, sqrt
from typing import NamedTuple

import numpy as np
from numpy.polynomial.legendre import leggauss

from ..utils import center_offset


class ApertureProjections(NamedTuple):
    """Rows are port modes, columns are shared tangential aperture fields."""

    left: np.ndarray
    right: np.ndarray


Coupling = np.ndarray | ApertureProjections


def _aperture_order(left, right, inradius):
    # The 5/8 truncation was checked against CST for small offsets. For a
    # narrow lens, limit the spatial frequencies on its shortest diameter
    # to those resolved by both ports. Keep TE11 and complete polarizations.
    n = min(left.N, right.N)
    modes = left.mode_info_list
    cutoff = min(left.mode_info_list[-1].kc, right.mode_info_list[-1].kc)
    m = ceil(5 * n / 8)
    while m > 2 and modes[m - 1].kc * left.r > cutoff * inradius:
        m -= 1
    if m < n and modes[m - 1].kc == modes[m].kc:
        m += 1
    return m


def _fields(guide, first, stop, x, y):
    ex = np.empty((stop - first, x.size))
    ey = np.empty_like(ex)
    for row, mode in enumerate(range(first, stop)):
        field = guide.get_mode_efield_distribution_at_gridpoints(mode, x, y)
        ex[row] = field.Ex.real.ravel()
        ey[row] = field.Ey.real.ravel()
    return ex, ey


def _project(guide, x, y, tx, ty):
    # Bound the temporary port-field storage even for thousands of modes.
    projection = np.empty((guide.N, len(tx)))
    for first in range(0, guide.N, 64):
        stop = min(first + 64, guide.N)
        ex, ey = _fields(guide, first, stop, x, y)
        projection[first:stop] = ex @ tx.T + ey @ ty.T
    return projection


def lens_projections(left, right, aperture_modes=None, radial_order=None, arc_order=None):
    """Project mapped circular modes on the intersection of two circular bores.

    The origin is the midpoint of the common diameter along the displacement.
    The two physical boundary arcs meet at angular quadrature endpoints.
    The equal, concentric limit is also defined for numerical checks.
    """
    dx, dy = center_offset(right, left)
    distance = hypot(dx, dy)
    if distance >= left.r + right.r:
        raise ValueError("Circular waveguides have no open common aperture.")
    if distance < abs(left.r - right.r):
        raise ValueError("Use the contained circular aperture for nested guides.")

    a = (left.r + right.r - distance) / 2
    if aperture_modes is None:
        aperture_modes = _aperture_order(left, right, a)
    if not 0 < aperture_modes <= min(left.N, right.N):
        raise ValueError("Choose an aperture order within both port truncations.")

    # Resolve the highest retained circular mode (kc * radius grows as sqrt(N)).
    size = sqrt(max(left.N, right.N))
    if radial_order is None:
        radial_order = max(16, ceil(1.4 * size) + 4)
    if arc_order is None:
        arc_order = max(32, ceil(3.5 * size) + 4)

    axis = atan2(dy, dx)
    ratio = (left.r - right.r) / distance if distance else 0.0
    h1 = (distance + (left.r - right.r)) / 2
    h2 = (distance - (left.r - right.r)) / 2
    # The upper intersection in coordinates about the common origin.
    corner_x = a * ratio
    corner_y = sqrt(a * (a + distance) * (1 - ratio**2))
    split = atan2(corner_y, corner_x)

    u, wr = leggauss(radial_order)
    r = left.r * (1 + u) / 2
    arcs = []
    for center, half_width, shift, radius in (
        (0.0, split, h1, left.r),
        (pi, pi - split, -h2, right.r),
    ):
        order = max(arc_order, ceil(arc_order * 2 * half_width / pi))
        v, wa = leggauss(order)
        theta = center + half_width * v
        # rho^2 + 2 shift cos(theta) rho = radius^2 - shift^2.
        # Rationalize the positive root near external tangency.
        linear = shift * np.cos(theta)
        constant = a * (2 * radius - a)
        root = np.sqrt(linear**2 + constant)
        scale = constant / (root + linear) / left.r
        derivative = shift * np.sin(theta) * scale / root
        arcs.append((theta + axis, wa * half_width, scale, derivative))

    angles, weights, scale, derivative = (
        np.concatenate(parts)[:, None] for parts in zip(*arcs)
    )
    cx, sy = np.cos(angles), np.sin(angles)
    x, y = cx * r, sy * r
    ex, ey = _fields(left, 0, aperture_modes, x, y)
    ex = ex.reshape(aperture_modes, *x.shape)
    ey = ey.reshape(aperture_modes, *x.shape)
    radial = ex * cx + ey * sy
    # det(DF) DF^(-T) maps the trial field and area element together.
    # This preserves zero tangential E around the mapped PEC rim.
    weights = weights * wr * (left.r / 2) * r
    tx = ((scale * ex + derivative * sy * radial) * weights).reshape(aperture_modes, -1)
    ty = ((scale * ey - derivative * cx * radial) * weights).reshape(aperture_modes, -1)
    del ex, ey, radial
    x, y = scale * x, scale * y
    ux, uy = np.cos(axis), np.sin(axis)
    return ApertureProjections(
        _project(left, x + h1 * ux, y + h1 * uy, tx, ty),
        _project(right, x - h2 * ux, y - h2 * uy, tx, ty),
    )
