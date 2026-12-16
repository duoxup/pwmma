#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Per-frequency solver session for a waveguide chain.

``ChainSolver`` hoists everything frequency-independent (array backend, dtype,
coupling matrices on the compute device, contraction flags) at construction.
Each frequency uses either a two-port cascade or the even and odd responses
of a longitudinally symmetric chain.
``calc_spars_of_wgchain`` (main.py) is a thin shim over ``sweep``.
"""
from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import waveguides.heavy_computation as hc
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from .config import Config
from .coupling_matrix import get_coupling_matrix, prepare_couplings
from .gpu import get_array_backend
from .inputs import Chain
from .numerics.center import CenterExpansion
from .numerics.cm_lens import ApertureProjections, Coupling
from .numerics.coaxial import prepare_runs
from .numerics.excitation import first_mode_basis
from .numerics.gsm import (
    apply_propagation_factors_to_smatrix,
    calc_transition_scattering_matrix,
    cascade_generalized_scattering_matrice,
    loaded_reflection,
)
from .surface_loss import get_surface_loss_matrices, junction_conductivities, surface_impedance

logger = logging.getLogger(__name__)


class ChainSolver:
    """One prepared solver session = Chain x Config.

    Hoists all frequency-independent state at construction:
      - array backend (numpy/cupy) and dtype from config
      - coupling matrices: computed via get_coupling_matrix(wgt, config)
        (or taken from ``cms=``), converted ONCE to backend arrays
      - end-face Gram matrices for finite junction conductivities
      - is_contraction flags (judge_cross_section_containment(wgt) == 2)
    Modal and surface impedances and propagation factors are computed per call.
    """

    def __init__(self, chain: Chain, config: Config,
                 cms: Sequence[Coupling] | None = None):
        self.chain = chain
        self.config = config
        cnp = get_array_backend(config.use_gpu)
        self._cnp = cnp
        self._dtype = cnp.complex64 if not config.use_double_precision else cnp.complex128

        backend_name = 'CuPy (GPU)' if cnp is not np else 'NumPy (CPU)'
        precision = 'complex128' if config.use_double_precision else 'complex64'
        logger.info('Backend: %s | Precision: %s | Waveguides: %d',
                    backend_name, precision, chain.n_wgs)

        self._junction_sigma = junction_conductivities(config, chain.n_wgs - 1)
        self._first_only = config.excitation_mode == 0
        self._rows = None
        if cms is not None:
            cms, self._is_contraction = prepare_couplings(
                chain.transitions, cms, cnp=cnp, dtype=self._dtype)
        if self._first_only:
            chain, cms, rows = first_mode_basis(chain, cms, cnp)
            if rows is not None:
                self._rows = tuple(cnp.asarray(i) for i in rows)
                logger.info("First-mode basis sizes: %s", [w.N for w in chain.wgs])
        self._basis = chain
        transitions = chain.transitions
        if cms is None:
            cms = [get_coupling_matrix(wgt, config) for wgt in transitions]
            cms, self._is_contraction = prepare_couplings(
                transitions, cms, cnp=cnp, dtype=self._dtype)
        self._cms = cms
        self._face_grams = []
        real_dtype = cnp.float64 if config.use_double_precision else cnp.float32
        for transition, sigma in zip(transitions, self._junction_sigma):
            faces = None
            if np.isfinite(sigma):
                grams = get_surface_loss_matrices(transition, config)
                if any(g is not None for g in grams):
                    faces = tuple(None if g is None else g.astype(real_dtype, copy=False)
                                  for g in grams)
            self._face_grams.append(faces)

        # An entire coaxial suffix can absorb the mirror loads. Other runs
        # connect to the ordinary cascade as two-port networks.
        self._runs = {}
        self._center_run = None
        self._prefix_end = len(transitions)
        for run in prepare_runs(chain, self._cms, self._face_grams, self._is_contraction, cnp):
            if chain.sym and run.stop == len(transitions):
                self._center_run = run
                self._prefix_end = run.start
            else:
                self._runs[run.start] = run
            for i in range(run.start, run.stop):
                self._cms[i] = self._face_grams[i] = None

        self._center = None
        if (chain.sym and self._center_run is None and not self._is_contraction[-1]
                and not isinstance(self._cms[-1], ApertureProjections)):
            self._prefix_end -= 1
            faces = self._face_grams.pop()
            self._center = CenterExpansion(
                transitions[-1], self._cms.pop(), None if faces is None else faces[1], cnp=cnp)

    def _wall_impedance(self, i, frequency):
        sigma = self._junction_sigma[i]
        return surface_impedance(frequency, sigma) if np.isfinite(sigma) else 0j

    def _run_walls(self, run, frequency):
        return [self._wall_impedance(i, frequency) for i in range(run.start, run.stop)]

    def _assemble_at(self, zarr_at_f, ps_at_f, frequency):
        blocks = self._cascade(zarr_at_f, ps_at_f, frequency)
        if not self._first_only:
            return blocks
        if self._rows is None:
            return tuple(s[:, :1].copy() for s in blocks)
        # Preserve physical response indices for both incidence directions.
        result = []
        for i, s in enumerate(blocks):
            port = 0 if i < 2 or self.chain.sym else -1
            column = self._cnp.zeros((self.chain.wgs[port].N, 1), dtype=self._dtype)
            column[self._rows[port], 0] = s[:, 0]
            result.append(column)
        return tuple(result)

    def _cascade(self, zarr_at_f, ps_at_f, frequency):
        """Return the four GSM blocks in the internal basis."""
        cnp = self._cnp
        prefix = None
        i = 0
        while i < self._prefix_end:
            run = self._runs.get(i)
            if run is not None:
                step = run.scattering(zarr_at_f, ps_at_f, self._run_walls(run, frequency))
            else:
                step = calc_transition_scattering_matrix(
                    self._cms[i], zarr_at_f[i], zarr_at_f[i + 1],
                    is_contraction=self._is_contraction[i], face_grams=self._face_grams[i],
                    surface_impedance=self._wall_impedance(i, frequency), cnp=cnp, dtype=self._dtype)
            prefix = step if prefix is None else cascade_generalized_scattering_matrice(
                prefix, step, p_int=ps_at_f[i], cnp=cnp)
            i = run.stop if run is not None else i + 1

        if not self.chain.sym:
            return apply_propagation_factors_to_smatrix(
                *prefix, ps_at_f[0], ps_at_f[-1], cnp=cnp)

        if self._center_run is not None:
            even, odd = self._center_run.reflections(
                zarr_at_f, ps_at_f, self._run_walls(self._center_run, frequency))
        elif self._center is not None:
            even, odd = self._center.reflections(
                zarr_at_f[-2], zarr_at_f[-1], ps_at_f[-1], self._wall_impedance(-1, frequency))
        else:
            even = loaded_reflection(prefix, ps_at_f[-1], cnp=cnp)
            odd = loaded_reflection(prefix, -ps_at_f[-1], cnp=cnp)
        if prefix is not None and self._prefix_end < self._basis.n_wgs - 1:
            p = ps_at_f[self._prefix_end]
            even = loaded_reflection(prefix, p[:, None] * even * p[None, :], cnp=cnp)
            odd = loaded_reflection(prefix, p[:, None] * odd * p[None, :], cnp=cnp)

        reflection = (even + odd) * 0.5
        transmission = (even - odd) * 0.5
        return apply_propagation_factors_to_smatrix(
            reflection, transmission, transmission, reflection, ps_at_f[0], ps_at_f[0], cnp=cnp)

    # ---- public API -----------------------------------------------------------

    def _smatrix_at_dev(self, f: float):
        """Backend-device (s11, s12, s21, s22) at ONE frequency (no host copy)."""
        cnp, dtype = self._cnp, self._dtype
        with threadpool_limits(limits=self.config.nproc):
            # scalar fs -> shape (1, N); take row 0
            zarr = [cnp.asarray(hc.impedance_array(wg, f), dtype=dtype)[0]
                    for wg in self._basis.wgs]
            ps = [cnp.asarray(hc.propagation_factor_array(wg, f), dtype=dtype)[0]
                  for wg in self._basis.wgs]
            return self._assemble_at(zarr, ps, f)

    def smatrix_at(self, f: float):
        """Generalized S-matrix (s11, s12, s21, s22) at ONE frequency.

        Returns numpy arrays (converted from GPU if needed), each of shape
        (N_response, N_incident). With excitation_mode=0, N_incident is one.
        """
        S = self._smatrix_at_dev(float(f))
        if self._cnp is not np:
            return tuple(x.get() for x in S)
        return tuple(S)

    def sweep(self, freqs, show_progress: bool = False, progress_callback=None):
        """Return four stacked (n_freq, N_response, N_incident) NumPy arrays.

        Symmetric chains use even and odd excitations to recover all four blocks.
        """
        cnp, dtype = self._cnp, self._dtype
        # heavy_computation is vectorized and pool-free; cap BLAS to
        # ``config.nproc`` so this in-process sweep uses ~nproc cores instead of
        # letting OpenBLAS saturate the machine.
        with threadpool_limits(limits=self.config.nproc):
            zarr_list = [cnp.asarray(hc.impedance_array(wg, freqs), dtype=dtype)
                         for wg in self._basis.wgs]
            ps_list = [cnp.asarray(hc.propagation_factor_array(wg, freqs), dtype=dtype)
                       for wg in self._basis.wgs]

        st11, st12, st21, st22 = [], [], [], []
        # The cascade runs serially in this process; cap its BLAS to ~nproc
        # cores so nproc=1 no longer saturates the machine.
        with threadpool_limits(limits=self.config.nproc):
            for idx_f, frequency in enumerate(tqdm(freqs, disable=not show_progress)):
                S = self._assemble_at([z[idx_f] for z in zarr_list],
                                      [p[idx_f] for p in ps_list], frequency)
                st11.append(S[0])
                st12.append(S[1])
                st21.append(S[2])
                st22.append(S[3])
                if progress_callback is not None:
                    progress_callback(idx_f + 1, len(freqs))

        st11 = np.stack([x.get() for x in st11]) if cnp is not np else np.stack(st11)
        st12 = np.stack([x.get() for x in st12]) if cnp is not np else np.stack(st12)
        st21 = np.stack([x.get() for x in st21]) if cnp is not np else np.stack(st21)
        st22 = np.stack([x.get() for x in st22]) if cnp is not np else np.stack(st22)

        return (st11, st12, st21, st22)
