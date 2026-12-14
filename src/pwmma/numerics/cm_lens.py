"""Common electric-field basis for a flush joint of two overlapping circular guides."""

from math import atan2, ceil, hypot, pi, sqrt
from typing import NamedTuple

import numpy as np
from numpy.polynomial.legendre import leggauss

from ..utils import center_offset
from .fields import _mode_attr_arrays, device_modes, potential_traces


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


# Bound temporary fields (mode count times quadrature point count per tile).
_FIELD_TILE = 1 << 20


def _fields(guide, modes, x, y, xp):
    """Transverse electric fields of one port, one tile of the aperture."""
    if xp is np:
        # Keep the waveguides evaluator as the independent CPU reference.
        ex = np.empty((len(modes["kc"]), x.size))
        ey = np.empty_like(ex)
        for idx in range(len(ex)):
            field = guide.get_mode_efield_distribution_at_gridpoints(idx, x, y)
            ex[idx] = field.Ex.real.ravel()
            ey[idx] = field.Ey.real.ravel()
        return ex, ey
    _, fx, fy, _ = potential_traces(guide, modes, x.ravel(), y.ravel(), xp)
    te = modes["mode_type"][:, None] == 1
    return xp.where(te, -fy, -fx), xp.where(te, fx, -fy)


def lens_projections(
    left, right, aperture_modes=None, radial_order=None, arc_order=None, *, cnp=np
):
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

    angles, weights, scale, derivative = (np.concatenate(parts)[:, None] for parts in zip(*arcs))
    # Tile over azimuth so that every mode remains available to the GEMMs.
    # Host work ends with quadrature nodes, geometry and 1-D mode metadata.
    angles, weights, scale, derivative, r, wr = map(
        cnp.asarray, (angles, weights, scale, derivative, r, wr)
    )
    ux, uy = np.cos(axis), np.sin(axis)
    ports = (left, right)
    modes = [device_modes(_mode_attr_arrays(wg), cnp) for wg in ports]
    trial = {key: value[:aperture_modes] for key, value in modes[0].items()}
    projections = ApertureProjections(
        *(cnp.zeros((wg.N, aperture_modes), dtype=cnp.float64) for wg in ports)
    )
    step = max(1, _FIELD_TILE // (max(left.N, right.N) * radial_order))
    for first in range(0, len(angles), step):
        tile = slice(first, first + step)
        cx, sy = cnp.cos(angles[tile]), cnp.sin(angles[tile])
        x, y = cx * r, sy * r
        ex, ey = _fields(left, trial, x, y, cnp)
        ex = ex.reshape(aperture_modes, *x.shape)
        ey = ey.reshape(aperture_modes, *x.shape)
        radial = ex * cx + ey * sy
        # det(DF) DF^(-T) maps the trial field and area element together.
        # This preserves zero tangential E around the mapped PEC rim.
        w = weights[tile] * wr * (left.r / 2) * r
        tx = ((scale[tile] * ex + derivative[tile] * sy * radial) * w).reshape(aperture_modes, -1)
        ty = ((scale[tile] * ey - derivative[tile] * cx * radial) * w).reshape(aperture_modes, -1)
        del ex, ey, radial
        x, y = scale[tile] * x, scale[tile] * y
        for wg, attrs, shift, out in zip(ports, modes, (h1, -h2), projections):
            ex, ey = _fields(wg, attrs, x + shift * ux, y + shift * uy, cnp)
            out += ex @ tx.T
            out += ey @ ty.T
    return projections
