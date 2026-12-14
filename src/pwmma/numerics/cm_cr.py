#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Coupling matrix between a small circular and a large rectangular waveguide.

Canonical small->large orientation: wg1 = circle (small), wg2 = rectangle
(large); the overlap is integrated over the small CIRCULAR aperture. This is the
mirror of cm_rc (small rect inside large circle) and is needed whenever a circle
is smaller than a rectangle (a rect->cir contraction, or a cir->rect expansion).

Method (Wei Zhao thesis sec 3.4, eqs. 3-133..3-140; same result derived from the
field overlap): the large RECTANGULAR mode is a finite sum of <=4 plane waves
(all of magnitude k_c,rect); each plane wave, integrated against a circular mode
over the disk, reduces analytically by Jacobi-Anger (azimuth, picks the q-th
harmonic) and a Lommel integral (radius). So every matrix element is closed form
with no quadrature.

Conventions match `waveguides` exactly (rect/circle fields and norm constants),
so the result is the physical mode overlap (+GT). DO NOT add an overall sign
(that was the cm_rc bug). Guarded by tests/test_cm_ground_truth.py.

Sign/prefactor summary (cir = small/wg1, rect = large/wg2):
  hh  (TE_cir, TE_rect):  area integral,  prefactor k_c,cir^2
  ee  (TM_cir, TM_rect):  area integral,  prefactor k_c,rect^2
  he  (TE_cir, TM_rect):  rim line integral (no Lommel)
  eh  (TM_cir, TE_rect):  == 0  (TM_cir potential vanishes on the disk rim)
"""
from __future__ import annotations

import numpy as np
from scipy.special import jv, jvp

from ..utils import center_offset
from .fields import bessel_and_derivative, device_modes, rim_bessel

_I_POW = (1.0, 1j, -1.0, -1j)


def _ipow(k: int) -> complex:
    """Exact i**k for integer k (avoids float drift of (1j)**k)."""
    return _I_POW[int(k) % 4]


def _phi_mn(a, b, m, n):
    """Angle of the rectangular mode's spatial-frequency vector (m*pi/a, n*pi/b)."""
    return np.arctan2(n * np.pi / b, m * np.pi / a)


def _lommel(q, kc_cir, kc_rect, R, *, cir_te):
    r"""\int_0^R J_q(kc_cir r) J_q(kc_rect r) r dr  (the thesis `int bb`).

    Uses the rim zero of the circular mode: J'_q(kc_cir R)=0 (TE) or
    J_q(kc_cir R)=0 (TM). Falls back to the confluent alpha->beta limit if the
    two cutoffs happen to coincide.
    """
    a_arg = kc_cir * R
    b_arg = kc_rect * R
    denom = kc_rect**2 - kc_cir**2
    if abs(denom) < 1e-12 * max(kc_rect**2, 1.0):
        return (R**2 / 2.0) * (jvp(q, b_arg)**2 + (1.0 - (q / b_arg)**2) * jv(q, b_arg)**2)
    if cir_te:   # J'_q(kc_cir R) == 0
        return -R * kc_rect * jv(q, a_arg) * jvp(q, b_arg) / denom
    return R * kc_cir * jvp(q, a_arg) * jv(q, b_arg) / denom   # J_q(kc_cir R) == 0


# ---- area-integral angular sums over the 4 rectangular plane waves -----------
def _rect_phases(a, b, m, n, dx, dy, xp=np):
    """Rectangular standing-wave phases at the circular aperture center."""
    xfactor = _ipow_vec(m, xp) * xp.exp(1j * m * np.pi * dx / a)
    yphase = n * np.pi * (0.5 + dy / b)
    return xfactor, yphase


def _sigma_cos_te(q, ipm, yphase, phi):    # circle cos-variant, TE rect (Psi=cos*cos)
    cn = np.cos(yphase)
    return 2 * cn * np.cos(q * phi) * (ipm + (-1)**q * ipm.conjugate())


def _sigma_sin_te(q, ipm, yphase, phi):    # circle sin-variant, TE rect
    sn = np.sin(yphase)
    return 2j * sn * np.sin(q * phi) * (ipm - (-1)**q * ipm.conjugate())


def _sigma_cos_tm(q, ipm, yphase, phi):    # circle cos-variant, TM rect (Phi=sin*sin)
    sn = np.sin(yphase)
    return 2j * sn * np.cos(q * phi) * (ipm - (-1)**q * ipm.conjugate())


def _sigma_sin_tm(q, ipm, yphase, phi):    # circle sin-variant, TM rect
    cn = np.cos(yphase)
    return 2 * cn * np.sin(q * phi) * (ipm + (-1)**q * ipm.conjugate())


# ---- hh : TE_cir x TE_rect  (area integral, prefactor k_c,cir^2) -------------

def _hh(a, b, R, m, n, q, kc_cir, kc_rect, norm_factor, sigma, dx, dy):
    phi = _phi_mn(a, b, m, n)
    intbb = _lommel(q, kc_cir, kc_rect, R, cir_te=True)
    ipm, yphase = _rect_phases(a, b, m, n, dx, dy)
    return kc_cir**2 * norm_factor * (np.pi / 2) * _ipow(q) * intbb * sigma(q, ipm, yphase, phi)


def hh_c(a, b, R, m, n, q, kc_cir, kc_rect, norm_factor, dx=0.0, dy=0.0):
    return _hh(a, b, R, m, n, q, kc_cir, kc_rect, norm_factor, _sigma_cos_te, dx, dy)


def hh_s(a, b, R, m, n, q, kc_cir, kc_rect, norm_factor, dx=0.0, dy=0.0):
    return _hh(a, b, R, m, n, q, kc_cir, kc_rect, norm_factor, _sigma_sin_te, dx, dy)


# ---- ee : TM_cir x TM_rect  (area integral, prefactor k_c,rect^2) ------------

def _ee(a, b, R, m, n, q, kc_cir, kc_rect, norm_factor, sigma, dx, dy):
    phi = _phi_mn(a, b, m, n)
    intbb = _lommel(q, kc_cir, kc_rect, R, cir_te=False)
    ipm, yphase = _rect_phases(a, b, m, n, dx, dy)
    return kc_rect**2 * norm_factor * (-(np.pi / 2)) * _ipow(q) * intbb * sigma(q, ipm, yphase, phi)


def ee_c(a, b, R, m, n, q, kc_cir, kc_rect, norm_factor, dx=0.0, dy=0.0):
    return _ee(a, b, R, m, n, q, kc_cir, kc_rect, norm_factor, _sigma_cos_tm, dx, dy)


def ee_s(a, b, R, m, n, q, kc_cir, kc_rect, norm_factor, dx=0.0, dy=0.0):
    return _ee(a, b, R, m, n, q, kc_cir, kc_rect, norm_factor, _sigma_sin_tm, dx, dy)


# ---- he : TE_cir x TM_rect  (rim line integral; no radial Lommel) ------------
# C_he = +/- norm * q * J_q(kc_cir R) * (pi/2) i^q * J_q(kc_rect R) * Sigma'
#   cos-variant uses +Sigma'_S(tm) ; sin-variant uses -Sigma'_C(tm).

def he_c(a, b, R, m, n, q, kc_cir, kc_rect, norm_factor, dx=0.0, dy=0.0):
    phi = _phi_mn(a, b, m, n)
    pref = norm_factor * q * jv(q, kc_cir * R) * (np.pi / 2) * _ipow(q) * jv(q, kc_rect * R)
    ipm, yphase = _rect_phases(a, b, m, n, dx, dy)
    return pref * _sigma_sin_tm(q, ipm, yphase, phi)


def he_s(a, b, R, m, n, q, kc_cir, kc_rect, norm_factor, dx=0.0, dy=0.0):
    phi = _phi_mn(a, b, m, n)
    pref = norm_factor * q * jv(q, kc_cir * R) * (np.pi / 2) * _ipow(q) * jv(q, kc_rect * R)
    ipm, yphase = _rect_phases(a, b, m, n, dx, dy)
    return -pref * _sigma_cos_tm(q, ipm, yphase, phi)


# ---- eh : TM_cir x TE_rect  == 0 (TM_cir potential is zero on the disk rim) --

def eh_c(*args, **kwargs):
    return 0.0


def eh_s(*args, **kwargs):
    return 0.0


# %% Vectorized kernel (production path; scalar hh/ee/he/eh above are the oracle)

_I_POW_ARR = np.array([1.0, 1j, -1.0, -1j])


def _ipow_vec(k, xp=np):
    """i**k for an integer array k (numpy modulo keeps negatives in range)."""
    return xp.asarray(_I_POW_ARR)[k % 4]


def _lommel_from_bessel(q, kc_cir, kc_rect, R, b_arg, jq_a, jpq_a, jq_b, jpq_b, cir_te, xp=np):
    """Vectorized _lommel from precomputed Bessel arrays (so a caller that needs
    both the TE and TM variants evaluates jv/jvp on the grid only once). The
    confluent (coincident-cutoff) limit is selected with xp.where after guarding
    the denominator so the general branch never divides by zero."""
    denom = kc_rect**2 - kc_cir**2
    mask = xp.abs(denom) < 1e-12 * xp.maximum(kc_rect**2, 1.0)
    safe = xp.where(mask, 1.0, denom)
    limit = (R**2 / 2.0) * (jpq_b**2 + (1.0 - (q / b_arg) ** 2) * jq_b**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        if cir_te:
            general = -R * kc_rect * jq_a * jpq_b / safe
        else:
            general = R * kc_cir * jpq_a * jq_b / safe
    return xp.where(mask, limit, general)


def _lommel_vec(q, kc_cir, kc_rect, R, cir_te):
    """Standalone vectorized _lommel (evaluates its own Bessel arrays)."""
    a_arg = kc_cir * R
    b_arg = kc_rect * R
    return _lommel_from_bessel(
        q,
        kc_cir,
        kc_rect,
        R,
        b_arg,
        jv(q, a_arg),
        jvp(q, a_arg),
        jv(q, b_arg),
        jvp(q, b_arg),
        cir_te,
    )


def block_vectorized(wg1, wg2, m1, m2, *, cnp=np):
    """(N1, N2) real coupling block for a cir(small) -> rec(large) junction.

    wg1 is the circle, wg2 the rectangle. Dispatch is on (mode_type_cir,
    mode_type_rec): (TE,TE)->hh, (TM,TM)->ee, (TE,TM)->he, (TM,TE)->eh=0; the
    circular mode's polar_dir selects the cos/sin angular sum.
    """
    orders = m1["mode_num1"]
    m1, m2 = device_modes(m1, cnp), device_modes(m2, cnp)
    R = wg1.r
    a, b = wg2.a, wg2.b
    q = m1["mode_num1"][:, None]
    kc_cir = m1["kc"][:, None]
    tc = m1["mode_type"][:, None]
    pc = m1["polar_dir"][:, None]
    mm = m2["mode_num1"][None, :]
    nn = m2["mode_num2"][None, :]
    kc_rect = m2["kc"][None, :]
    tr = m2["mode_type"][None, :]
    norm = (m1["plus_dir"] * m1["norm_constant"])[:, None] * m2["norm_constant"][None, :]

    phi = cnp.arctan2(nn * np.pi / b, mm * np.pi / a)
    dx, dy = center_offset(wg1, wg2)
    ipm, yphase = _rect_phases(a, b, mm, nn, dx, dy, cnp)
    ipmm = ipm.conjugate()
    cn, sn = cnp.cos(yphase), cnp.sin(yphase)
    sgnq = (-1.0) ** q
    cosqphi = cnp.cos(q * phi)
    sinqphi = cnp.sin(q * phi)
    sig_cos_te = 2 * cn * cosqphi * (ipm + sgnq * ipmm)
    sig_sin_te = 2j * sn * sinqphi * (ipm - sgnq * ipmm)
    sig_cos_tm = 2j * sn * cosqphi * (ipm - sgnq * ipmm)
    sig_sin_tm = 2 * cn * sinqphi * (ipm + sgnq * ipmm)

    ipq = _ipow_vec(q, cnp)
    # Shared Bessel arrays: jv/jvp on the (N1,N2) grid are evaluated once and
    # reused across the TE and TM Lommel integrals and the he prefactor.
    a_arg = kc_cir * R  # (N1,1)
    b_arg = kc_rect * R  # (1,N2)
    jq_a, jpq_a = bessel_and_derivative(q, a_arg, cnp)
    jq_b, jpq_b = rim_bessel(orders, b_arg, cnp)
    lom_te = _lommel_from_bessel(q, kc_cir, kc_rect, R, b_arg, jq_a, jpq_a, jq_b, jpq_b, True, cnp)
    lom_tm = _lommel_from_bessel(q, kc_cir, kc_rect, R, b_arg, jq_a, jpq_a, jq_b, jpq_b, False, cnp)

    is_c = pc == 1
    sig_te = cnp.where(is_c, sig_cos_te, sig_sin_te)
    sig_tm = cnp.where(is_c, sig_cos_tm, sig_sin_tm)
    he_sig = cnp.where(is_c, sig_sin_tm, -sig_cos_tm)

    hh_block = kc_cir**2 * norm * (np.pi / 2) * ipq * lom_te * sig_te
    ee_block = kc_rect**2 * norm * (-(np.pi / 2)) * ipq * lom_tm * sig_tm
    pref = norm * q * jq_a * (np.pi / 2) * ipq * jq_b
    he_block = pref * he_sig

    return cnp.where(
        tc == 1,
        cnp.where(tr == 1, hh_block.real, he_block.real),
        cnp.where(tr == 1, 0.0, ee_block.real),
    )
