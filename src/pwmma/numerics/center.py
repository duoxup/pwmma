"""Prepare the centre junction of a longitudinally symmetric chain."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .coaxial import orders, preserves_orders
from .gsm import calc_center_reflections

# Below these dense system sizes, dispatching a solve per order costs more
# than the arithmetic it saves. GPU launches have a higher crossover.
_MIN_CPU_SIZE = 128
_MIN_GPU_SIZE = 640


class _OrderBlock(NamedTuple):
    feed: np.ndarray
    center: np.ndarray
    coupling: np.ndarray
    gram: np.ndarray | None


def _azimuthal_blocks(transition, cm, gram, cnp):
    """Pack the orders shared by two coaxial circles once, in the solver backend."""
    feed, center = transition.wg1, transition.wg2
    # PEC can already eliminate the centre modes on the smaller side.
    size = center.N if gram is not None else min(feed.N, center.N)
    if size < (_MIN_CPU_SIZE if cnp is np else _MIN_GPU_SIZE):
        return None

    if not preserves_orders(feed, center, cm, cnp):
        return None

    qf, qc = orders(feed), orders(center)
    blocks = []
    for q in np.intersect1d(qf, qc):
        i = cnp.asarray(np.flatnonzero(qf == q))
        j = cnp.asarray(np.flatnonzero(qc == q))
        # Keep TE, TM and both angular polarizations together within an order.
        g = None if gram is None else gram[cnp.ix_(j, j)]
        blocks.append(_OrderBlock(i, j, cm[cnp.ix_(i, j)], g))
    return blocks


class CenterExpansion:
    """Frequency-independent data for the even and odd centre loads."""

    def __init__(self, transition, cm, gram, *, cnp):
        self.cnp = cnp
        self.blocks = _azimuthal_blocks(transition, cm, gram, cnp)
        if self.blocks is None:
            self.cm = cm
            self.gram = gram

    def reflections(self, zs, zl, p, surface_impedance):
        cnp = self.cnp
        if self.blocks is None:
            return calc_center_reflections(
                self.cm, zs, zl, p, cnp=cnp, gram=self.gram, surface_impedance=surface_impedance)

        # A feed order absent from the centre has zero coupling and reflects
        # with +I in both parities. Centre-only orders receive no excitation.
        even = cnp.eye(len(zs), dtype=zs.dtype)
        odd = even.copy()
        for i, j, cm, gram in self.blocks:
            idx = cnp.ix_(i, i)
            even[idx], odd[idx] = calc_center_reflections(
                cm, zs[i], zl[j], p[j], cnp=cnp, gram=gram, surface_impedance=surface_impedance)
        return even, odd
