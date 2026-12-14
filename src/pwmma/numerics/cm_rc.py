#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jan 11 20:04:46 2026

Coupling matrix between small rec. and large cir. waveguides
@author: duoxup
"""

import numpy as np

from ..utils import center_offset
from .fields import device_modes


def _fourier_integrals(m, beta, half_phase):
    """Integrals of cos(m*pi*t) and sin(m*pi*t) times exp(-i*beta*t), 0 <= t <= 1."""
    # Integrate the two complex exponentials separately. sinc(0) = 1
    # supplies the limits at beta = +/- m*pi, including m = beta = 0.
    order_phase = (1, 1j, -1, -1j)[m % 4]
    u = beta / (2 * np.pi)
    plus = order_phase * np.sinc(u - m / 2)
    minus = order_phase.conjugate() * np.sinc(u + m / 2)
    return half_phase * ((plus + minus) / 2), half_phase * ((plus - minus) / (2j))


def _integrals_for_order(m, betad):
    order = int(round(m))
    if not np.isclose(m, order):
        raise ValueError(f"m must be integer-like, got {m!r}")
    beta = np.asarray(betad, dtype=float)
    return _fourier_integrals(order, beta, np.exp(-0.5j * beta))


def imc_vec(m, betad, rtol=None, atol=None):
    """Cosine integral. The sinc form also covers resonance for any tolerance."""
    return _integrals_for_order(m, betad)[0]


def ims_vec(m, betad, rtol=None, atol=None):
    """Sine integral with the same calling convention as imc_vec."""
    return _integrals_for_order(m, betad)[1]


def imm_vec_safe(m, M, rtol=None, atol=None):
    if m == 0:
        beta = np.asarray(M, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.expm1(-1j * beta) / beta**2
    return ims_vec(m, M) / (m * np.pi)


ImC = imc_vec
ImS = ims_vec
ImM = imm_vec_safe


def c_l(idx, N):
    return np.cos(idx * 2 * np.pi / N)


def s_l(idx, N):
    return np.sin(idx * 2 * np.pi / N)


def c_l_m(idx, m, N):
    return np.cos(idx * 2 * np.pi * m / N)


def s_l_m(idx, m, N):
    return np.sin(idx * 2 * np.pi * m / N)


def phase(idx, N, kc_qr, x1, y1):
    return np.exp(-1j * kc_qr * ((c_l(idx, N)) * x1 + s_l(idx, N) * y1))


# These transcribe Wei Zhao's thesis eqs. (3-146)/(3-147)/(3-148) for the
# large-circle / small-rect step. The summand carries NO leading sign there; an
# earlier stray leading '-' made the whole rec<->cir coupling matrix the
# negative of the physical mode overlap (cm_rr/cm_cc were already correct),
# which corrupted only the transmission phase of mixed rec<->cir junctions.
# Regression guard: tests/test_cm_ground_truth.py. Do NOT reintroduce the '-'.


def hh_c(a, b, R, m, n, q, r, N, kc_mn, kc_qr, norm_factor, x1=None, y1=None):
    x1 = -a / 2 if x1 is None else x1
    y1 = -b / 2 if y1 is None else y1
    idx = np.arange(N, dtype=float)
    inner = (
        c_l_m(idx, q, N)
        * phase(idx, N, kc_qr, x1, y1)
        * a
        * b
        * imc_vec(m, kc_qr * c_l(idx, N) * a)
        * imc_vec(n, kc_qr * s_l(idx, N) * b)
    )
    return kc_mn**2 * norm_factor * (1j) ** q / N * np.sum(inner)


def hh_s(a, b, R, m, n, q, r, N, kc_mn, kc_qr, norm_factor, x1=None, y1=None):
    x1 = -a / 2 if x1 is None else x1
    y1 = -b / 2 if y1 is None else y1
    kc_mn = np.sqrt((m * np.pi / a) ** 2 + (n * np.pi / b) ** 2)
    idx = np.arange(N, dtype=float)
    inner = (
        s_l_m(idx, q, N)
        * phase(idx, N, kc_qr, x1, y1)
        * a
        * b
        * imc_vec(m, kc_qr * c_l(idx, N) * a)
        * imc_vec(n, kc_qr * s_l(idx, N) * b)
    )
    return kc_mn**2 * norm_factor * (1j) ** q / N * np.sum(inner)


def eh_c(*args, **kwargs):
    return 0.0


def eh_s(*args, **kwargs):
    return 0.0


def he_c(a, b, R, m, n, q, r, N, kc_mn, kc_qr, norm_factor, x1=None, y1=None):  # QqrmnC
    x1 = -a / 2 if x1 is None else x1
    y1 = -b / 2 if y1 is None else y1
    idx = np.arange(N, dtype=float)
    inner = (
        c_l_m(idx, q, N)
        * phase(idx, N, kc_qr, x1, y1)
        * a
        * b
        * (
            c_l(idx, N)
            * n
            * np.pi
            / b
            * imc_vec(m, kc_qr * c_l(idx, N) * a)
            * ims_vec(n, kc_qr * s_l(idx, N) * b)
            - s_l(idx, N)
            * m
            * np.pi
            / a
            * ims_vec(m, kc_qr * c_l(idx, N) * a)
            * imc_vec(n, kc_qr * s_l(idx, N) * b)
        )
    )
    return kc_qr * norm_factor * (1j) ** (q + 1) / N * np.sum(inner)


def he_s(a, b, R, m, n, q, r, N, kc_mn, kc_qr, norm_factor, x1=None, y1=None):
    x1 = -a / 2 if x1 is None else x1
    y1 = -b / 2 if y1 is None else y1
    idx = np.arange(N, dtype=float)
    inner = (
        s_l_m(idx, q, N)
        * phase(idx, N, kc_qr, x1, y1)
        * a
        * b
        * (
            c_l(idx, N)
            * n
            * np.pi
            / b
            * imc_vec(m, kc_qr * c_l(idx, N) * a)
            * ims_vec(n, kc_qr * s_l(idx, N) * b)
            - s_l(idx, N)
            * m
            * np.pi
            / a
            * ims_vec(m, kc_qr * c_l(idx, N) * a)
            * imc_vec(n, kc_qr * s_l(idx, N) * b)
        )
    )
    return kc_qr * norm_factor * (1j) ** (q + 1) / N * np.sum(inner)


def ee_c(a, b, R, m, n, q, r, N, kc_mn, kc_qr, norm_factor, x1=None, y1=None):  # EqrmnC
    x1 = -a / 2 if x1 is None else x1
    y1 = -b / 2 if y1 is None else y1
    idx = np.arange(N, dtype=float)
    inner = (
        c_l_m(idx, q, N)
        * phase(idx, N, kc_qr, x1, y1)
        * a
        * b
        * ims_vec(m, kc_qr * c_l(idx, N) * a)
        * ims_vec(n, kc_qr * s_l(idx, N) * b)
    )
    return kc_qr**2 * norm_factor * (1j) ** q / N * np.sum(inner)


def ee_s(a, b, R, m, n, q, r, N, kc_mn, kc_qr, norm_factor, x1=None, y1=None):
    x1 = -a / 2 if x1 is None else x1
    y1 = -b / 2 if y1 is None else y1
    idx = np.arange(N, dtype=float)
    inner = (
        s_l_m(idx, q, N)
        * phase(idx, N, kc_qr, x1, y1)
        * a
        * b
        * ims_vec(m, kc_qr * c_l(idx, N) * a)
        * ims_vec(n, kc_qr * s_l(idx, N) * b)
    )
    return kc_qr**2 * norm_factor * (1j) ** q / N * np.sum(inner)


# %% Vectorized kernel (production path; the scalar hh_*/he_*/ee_* above are the oracle)

# Azimuthal quadrature points. Matches the hardcoded 1000 the scalar dispatch
# (cm._wrapper_rec2cir) passes; do not change one without the other.
_N_QUAD = 1000

# Storage budget for the four real Fourier tables. Matmul workspace,
# temporary products and the result are separate.
_CHUNK_BYTES = 64 * 2**20


def _im_tables(orders, beta, xp):
    """Real amplitudes after factoring the midpoint phase out of ImC and ImS.

    With u = beta/(2*pi), ImC = exp(-i*beta/2) i**m C and
    ImS = exp(-i*beta/2) i**(m-1) S. This is the same sinc pair as
    _fourier_integrals, with angles contiguous for batched real GEMMs.
    """
    m = orders[None, :, None]
    u = beta[:, None, :] / (2 * np.pi)
    plus = 0.5 * xp.sinc(u - m / 2)
    minus = xp.where(m % 2 == 0, 0.5, -0.5) * xp.sinc(u + m / 2)
    return plus + minus, plus - minus


def block_vectorized(wg1, wg2, m1, m2, n_quad=_N_QUAD, *, cnp=np):
    """Rectangular aperture in a circular guide, by azimuthal quadrature.

    Each per-angle integral separates in x and y. A batched matrix product
    over angles gives every (m,n) pair for each circular mode. The midpoint
    phases cancel the lower-left corner shift, leaving only the signed
    center displacement. The remaining common phase is i**(q+m+n), with
    a minus sign on TM/TM because both rectangular factors are sine terms.
    """
    a, b = wg1.a, wg1.b
    dx, dy = center_offset(wg1, wg2)
    mvals, mi = np.unique(m1["mode_num1"], return_inverse=True)
    nvals, ni = np.unique(m1["mode_num2"], return_inverse=True)
    mvals, mi, nvals, ni = map(cnp.asarray, (mvals, mi, nvals, ni))
    rec, cir = device_modes(m1, cnp), device_modes(m2, cnp)
    m, n = rec["mode_num1"], rec["mode_num2"]
    q = cir["mode_num1"]
    te_rec = rec["mode_type"] == 1
    norm_cir = cir["plus_dir"] * cir["norm_constant"]
    angle = cnp.arange(n_quad, dtype=float) * (2 * np.pi / n_quad)
    cx, sy = cnp.cos(angle), cnp.sin(angle)
    displacement = dx * cx + dy * sy if dx or dy else None
    out = cnp.empty((m.size, q.size), dtype=cnp.float64)

    def product(x, y, weight):
        # Gather by (m, n) only after the angular reduction.
        grid = (x * weight[:, None, :]) @ y.swapaxes(1, 2)
        return grid[:, mi, ni]

    def chunk(js):
        k = cir["kc"][js, None]
        phi = q[js, None] * angle
        angular = cnp.where(cir["polar_dir"][js, None] == 1, cnp.cos(phi), cnp.sin(phi))
        gc, gs = _im_tables(mvals, k * (cx * a), cnp)
        hc, hs = _im_tables(nvals, k * (sy * b), cnp)
        te_cir = cir["mode_type"][js, None] == 1

        def integrate(weight):
            hh = product(gc, hc, weight) * rec["kc"] ** 2
            he = k * (
                product(gc, hs, weight * cx) * (n * np.pi / b)
                - product(gs, hc, weight * sy) * (m * np.pi / a)
            )
            ee = -(k**2) * product(gs, hs, weight)
            return cnp.where(te_rec, cnp.where(te_cir, hh, he), cnp.where(te_cir, 0.0, ee))

        # Re[i**p exp(-i*shift)] selects +/-cos or +/-sin by p mod 4.
        phase = (q[js, None] + (m + n)) % 4
        if displacement is None:
            block = cnp.where(phase % 2 == 0, integrate(angular), 0.0)
        else:
            shift = k * displacement
            block = cnp.where(
                phase % 2 == 0,
                integrate(angular * cnp.cos(shift)),
                integrate(angular * cnp.sin(shift)),
            )
        scale = norm_cir[js, None] * rec["norm_constant"] * (a * b / n_quad)
        return (scale * cnp.where(phase < 2, block, -block)).T

    per_mode = 2 * (mvals.size + nvals.size) * n_quad * 8
    step = max(1, _CHUNK_BYTES // per_mode)
    for start in range(0, q.size, step):
        js = slice(start, start + step)
        out[:, js] = chunk(js)
    return out
