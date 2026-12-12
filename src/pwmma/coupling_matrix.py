#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan 15 22:21:39 2026

@author: duoxup
"""

import logging

import numpy as np
from threadpoolctl import threadpool_limits

from .config import Config
from .inputs import Transition
from .io.numpy import read_coupling_matrix_from_cache, save_coupling_matrix_to_cache
from .numerics.cm import calc_coupling_matrix
from .numerics.cm_lens import ApertureProjections, Coupling
from .utils import PARTIAL_CIRCULAR_OVERLAP, judge_cross_section_containment

logger = logging.getLogger(__name__)


def get_coupling_matrix(wgt: Transition, config: Config) -> Coupling:
    """Return a port-to-port matrix or two common-aperture projections in chain order."""
    flag_csc = judge_cross_section_containment(wgt)
    if flag_csc == 0:
        return np.eye(wgt.wg1.N, wgt.wg2.N)
    wgt_s2l = wgt.swap() if flag_csc == 2 else wgt
    wg1, wg2 = wgt.wg1, wgt.wg2
    logger.debug('Computing coupling matrix: %s(N=%d) -> %s(N=%d)',
                 wg1.cross_tag, wg1.N, wg2.cross_tag, wg2.N)

    cm = None
    if config.cm_cache_dir is not None and config.try_read_cm_from_cache:
        try:
            cm = read_coupling_matrix_from_cache(wgt_s2l, config.cm_cache_dir)
            logger.info('Coupling matrix loaded from cache: %s', config.cm_cache_dir)
        except FileNotFoundError:
            logger.info('Coupling matrix not found in cache, computing...')
            cm = None
    if cm is None:
        # All four junction families are vectorized and run in-process; the
        # rec->cir kernel's batched GEMMs go to BLAS, so cap its threads to
        # ~nproc cores (the pipeline-wide "use about this many cores" budget).
        with threadpool_limits(limits=config.nproc):
            cm = calc_coupling_matrix(wgt_s2l)
        if isinstance(cm, ApertureProjections):
            logger.debug('Aperture projections: %s, %s', cm.left.shape, cm.right.shape)
        else:
            logger.debug('Coupling matrix computed, shape=%s', cm.shape)
        if config.cm_cache_dir is not None and config.save_cm_to_cache:
            save_coupling_matrix_to_cache(cm, wgt_s2l, config.cm_cache_dir)
            logger.info('Coupling matrix saved to cache: %s', config.cm_cache_dir)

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
