#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan 15 22:21:39 2026

@author: duoxup
"""

import numpy as np
from threadpoolctl import threadpool_limits

from .config import Config
from .inputs import Transition
from .io import cached_coupling
from .numerics.cm import calc_coupling_matrix
from .numerics.cm_lens import ApertureProjections, Coupling
from .utils import PARTIAL_CIRCULAR_OVERLAP, judge_cross_section_containment


def get_coupling_matrix(wgt: Transition, config: Config) -> Coupling:
    """Return a port-to-port matrix or two common-aperture projections in chain order."""
    flag_csc = judge_cross_section_containment(wgt)
    if flag_csc == 0:
        return np.eye(wgt.wg1.N, wgt.wg2.N)
    wgt_s2l = wgt.swap() if flag_csc == 2 else wgt

    def compute() -> Coupling:
        with threadpool_limits(limits=config.nproc):
            return calc_coupling_matrix(wgt_s2l)

    cm = cached_coupling(wgt_s2l, config.cache, compute)
    return cm.T if flag_csc == 2 else cm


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
            if (left.ndim != 2 or right.ndim != 2
                    or left.shape[0] != transition.wg1.N or right.shape[0] != transition.wg2.N
                    or left.shape[1] != right.shape[1] or left.shape[1] == 0):
                raise ValueError("Aperture projections do not match the two port mode counts.")
            prepared.append(ApertureProjections(cnp.asarray(left, dtype=dtype),
                                                cnp.asarray(right, dtype=dtype)))
        else:
            prepared.append(cnp.asarray(cm, dtype=dtype))
        contractions.append(geometry == 2)
    return prepared, contractions
