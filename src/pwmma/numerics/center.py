"""Prepare the centre junction of a longitudinally symmetric chain."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..utils import center_offset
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


def _orders(guide):
    return np.fromiter((m.mode_num1 for m in guide.mode_info_list), dtype=int, count=guide.N)


def _azimuthal_blocks(transition, cm, gram, cnp):
    """Pack the orders shared by two coaxial circles once, in the solver backend."""
    feed, center = transition.wg1, transition.wg2
    if feed.cross_tag != "cir" or center.cross_tag != "cir" or center_offset(feed, center) != (0, 0):
        return None

    # PEC can already eliminate the centre modes on the smaller side.
    size = center.N if gram is not None else min(feed.N, center.N)
    if size < (_MIN_CPU_SIZE if cnp is np else _MIN_GPU_SIZE):
        return None

    qf, qc = _orders(feed), _orders(center)
    # A caller may supply a coupling matrix that breaks the geometric symmetry.
    # The analytical coaxial kernel gives exact zeros between different orders.
    different = cnp.asarray(qf)[:, None] != cnp.asarray(qc)[None, :]
    if cnp.any(different & (cm != 0)):
        return None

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
