#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan 15 22:21:39 2026

@author: duoxup
"""

import numpy as np
from threadpoolctl import threadpool_limits

from .config import Config
from .gpu import as_numpy, get_array_backend
from .inputs import Transition
from .io import cached_coupling
from .numerics.cm import calc_coupling_matrix
from .numerics.cm_lens import ApertureProjections, Coupling
from .utils import PARTIAL_CIRCULAR_OVERLAP, judge_cross_section_containment


def get_coupling_matrix(wgt: Transition, config: Config) -> Coupling:
    """Return real FP64 coupling data in chain order on the configured device.

    A partially overlapping circular joint gives two aperture projections.
    Both cache hits and newly constructed matrices follow the same device policy.
    """
    flag_csc = judge_cross_section_containment(wgt)
    cnp = get_array_backend(config.use_gpu)
    if flag_csc == 0:
        return cnp.eye(wgt.wg1.N, wgt.wg2.N)
    wgt_s2l = wgt.swap() if flag_csc == 2 else wgt

    def compute() -> Coupling:
        with threadpool_limits(limits=config.nproc):
            return calc_coupling_matrix(wgt_s2l, cnp=cnp)

    cm = cached_coupling(wgt_s2l, config.cache, compute)
    if cnp is not np:
        cm = _to_backend(cm, cnp)
    return cm.T if flag_csc == 2 else cm


def _to_backend(cm, cnp, dtype=None):
    def convert(block):
        if cnp is np:
            block = as_numpy(block)
        return cnp.asarray(block, dtype=dtype)

    if isinstance(cm, ApertureProjections):
        return ApertureProjections(convert(cm.left), convert(cm.right))
    return convert(cm)


def prepare_couplings(transitions, cms, *, cnp, dtype):
    """Validate precomputed junction data and transfer it once per sweep."""
    prepared = []
    contractions = []
    for transition, cm in zip(transitions, cms, strict=True):
        geometry = judge_cross_section_containment(transition)
        if isinstance(cm, ApertureProjections) != (geometry == PARTIAL_CIRCULAR_OVERLAP):
            raise ValueError("Partial circular overlap requires two aperture projections.")
        if isinstance(cm, ApertureProjections):
            left, right = cm
            if (
                left.ndim != 2
                or right.ndim != 2
                or left.shape[0] != transition.wg1.N
                or right.shape[0] != transition.wg2.N
                or left.shape[1] != right.shape[1]
                or left.shape[1] == 0
            ):
                raise ValueError("Aperture projections do not match the two port mode counts.")
        prepared.append(_to_backend(cm, cnp, dtype))
        contractions.append(geometry == 2)
    return prepared, contractions
