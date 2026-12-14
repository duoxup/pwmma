"""Frequency-independent junction data and good-conductor surface impedance."""

from __future__ import annotations

import math
from numbers import Real
from typing import NamedTuple

import numpy as np
from threadpoolctl import threadpool_limits

from .config import Config
from .gpu import get_array_backend
from .inputs import Transition
from .io import cached_surface_loss
from .numerics.green import surface_gram
from .utils import PARTIAL_CIRCULAR_OVERLAP, judge_cross_section_containment


class SurfaceGrams(NamedTuple):
    """Geometry in chain order. None marks a guide with no exposed end face."""

    left: np.ndarray | None
    right: np.ndarray | None


def junction_conductivities(config: Config, count: int) -> list[float]:
    """Resolve the user's conductivity settings before doing any matrix work."""
    value = config.junction_sigma
    if value is None or isinstance(value, Real):
        values = [value] * count
    else:
        try:
            values = tuple(value)
        except TypeError as exc:
            raise ValueError("junction_sigma needs a real conductivity or a sequence") from exc
        if isinstance(value, (str, bytes)) or len(values) != count:
            raise ValueError(f"junction_sigma needs one conductivity or {count} transition values")
    result = []
    for sigma in values:
        if sigma is None:
            sigma = math.inf
        if isinstance(sigma, bool) or not isinstance(sigma, Real) or not sigma > 0:
            raise ValueError("junction_sigma must be positive in S/m, +inf or None for PEC")
        result.append(float(sigma))
    return result


def surface_impedance(frequency: float, sigma: float) -> complex:
    """Ohms for a nonmagnetic thick conductor in the exp(+j omega t) convention."""
    return (1 + 1j) * math.sqrt(math.pi * frequency * (4e-7 * math.pi) / sigma)


def get_surface_loss_matrices(transition: Transition, config: Config) -> SurfaceGrams:
    """Compute or load both real FP64 geometry matrices, independent of conductivity.

    Results stay on the selected NumPy/CuPy backend. Only a partial circular
    overlap has metal on both sides. A uniform interface has none.
    """
    flag = judge_cross_section_containment(transition)
    if flag == 0:
        return SurfaceGrams(None, None)
    xp = get_array_backend(config.use_gpu)

    def face(guide, other, side):
        gram = cached_surface_loss(
            transition,
            config.cache,
            lambda: surface_gram(guide, other, cnp=xp),
            side=side if flag == PARTIAL_CIRCULAR_OVERLAP else None,
        )
        return xp.asarray(gram)

    left, right = transition.wg1, transition.wg2
    with threadpool_limits(limits=config.nproc):
        return SurfaceGrams(
            None if flag == 1 else face(left, right, "left"),
            None if flag == 2 else face(right, left, "right"),
        )
