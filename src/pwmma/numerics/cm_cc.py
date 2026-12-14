#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jan 11 20:04:45 2026

@author: duoxup
"""


import numpy as np
from scipy.special import jv, jvp

from ..utils import center_offset
from .fields import bessel_and_derivative, bessel_neighbours, device_modes, rim_bessel

# The scalar 16 wrappers (hh_cc ... ee_ss) and cores (_hh_com/_he_com/_ee_com)
# below are the reference oracle; the production path is block_vectorized at the
# bottom of this file.

# Relative tolerance for the removable-singularity branch in _hh_com / _ee_com.
# When the two guides' transverse cutoffs coincide (kc1 == kc2) the 1/(kc1^2-kc2^2)
# factor is a removable 0/0 and is replaced by its analytic limit. With full-precision
# Bessel zeros the coincidence is exact, so a tight tolerance only catches floating
# cancellation near the pole. See local/PATCH-cm_cc-removable-singularity.md (§5.3).
_KC_RTOL = 1e-7

def A(q1, q2, theta=0):
    return np.cos((q1+q2) * theta)

def B(q1, q2, theta=0):
    return np.sin((q1+q2)  * theta)

def C(q1, q2, theta=0):
    return np.cos((q1-q2)  * theta)

def D(q1, q2, theta=0):
    return np.sin((q1-q2)  * theta)

def phase_parity(x: int):
    x_int = int(x)
    sgn = -1.0 if (x_int % 2) else 1.0
    return sgn

def _hh_com(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor):
    kc1 = x1 / r01
    kc2 = x2 / r02
    if np.isclose(kc1, kc2, rtol=_KC_RTOL, atol=0.0):
        # removable singularity kc1 == kc2: analytic limit (cir mode is TE,
        # J'_q(x1) == 0). See local/PATCH-cm_cc-removable-singularity.md §4.
        return phase_parity(q1) * np.pi * norm_factor * (x1**2 - q1**2) * jv(q1, x1)**2 / 2
    return  phase_parity(q1) * np.pi / r01 / r02 * norm_factor * x1**2 * x2 * \
        jv(q1, x1) * jvp(q1, x2 * r01 /r02) / ( kc1**2 - kc2**2)

def _he_com(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor):
    return phase_parity(q1) * q1 * np.pi * norm_factor * \
        jv(q1, x1) * jv(q1, x2 * r01 / r02)

def _ee_com(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor):
    kc1 = x1 / r01
    kc2 = x2 / r02
    if np.isclose(kc1, kc2, rtol=_KC_RTOL, atol=0.0):
        # removable singularity kc1 == kc2: analytic limit (cir mode is TM,
        # J_q(x1) == 0). The L'Hopital -1 cancels the (q1+1) parity -> q1.
        return phase_parity(q1) * np.pi * norm_factor * x1**2 * jvp(q1, x1)**2 / 2
    return phase_parity(q1 + 1) * np.pi * norm_factor * (x2/r02)**2 * x1 * \
        jvp(q1, x1) * jv(q1, x2 * r01 / r02) / ( kc1**2 - kc2**2)



def hh_cc(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor, d=0, theta=0):   #M2HCC
    return _hh_com(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor) * \
        (jv(q1 + q2, x2 / r02 * d) * A(q2, q1, theta) + \
         phase_parity(q2) * jv(q1 - q2, x2 / r02 * d) * C(q2, q1, theta))

def hh_sc(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor, d=0, theta=0):
    return _hh_com(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor) * \
        (jv(q1 + q2, x2 / r02 * d) * B(q2, q1, theta) + \
         phase_parity(q2) * jv(q1 - q2, x2 / r02 * d) * -D(q2, q1, theta))

def hh_cs(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor, d=0, theta=0):
    return _hh_com(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor) * \
        (jv(q1 + q2, x2 / r02 * d) * B(q2, q1, theta) + \
         phase_parity(q2) * jv(q1 - q2, x2 / r02 * d) * D(q2, q1, theta))

def hh_ss(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor, d=0, theta=0):
    return _hh_com(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor) * \
        (jv(q1 + q2, x2 / r02 * d) * -A(q2, q1, theta) + \
         phase_parity(q2) * jv(q1 - q2, x2 / r02 * d) * C(q2, q1, theta))

def eh_cc(*args, **kwargs):
    return 0.

def eh_sc(*args, **kwargs):
    return 0.

def eh_cs(*args, **kwargs):
    return 0.

def eh_ss(*args, **kwargs):
    return 0.



def he_sc(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor, d=0, theta=0):   #M2QCC
    return _he_com(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor) * \
        (jv(q1 + q2, x2 / r02 *d) * A(q2, q1, theta) - \
         phase_parity(q2) * jv(q1 - q2, x2 / r02 * d) * -C(q2, q1, theta))

def he_cc(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor, d=0, theta=0):
    return _he_com(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor) * \
        (jv(q1 + q2, x2 / r02 *d) * -B(q2, q1, theta) + \
         phase_parity(q2) * jv(q1 - q2, x2 / r02 * d) * D(q2, q1, theta))

def he_ss(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor, d=0, theta=0):
    return _he_com(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor) * \
        (jv(q1 + q2, x2 / r02 *d) * B(q2, q1, theta) + \
         phase_parity(q2) * jv(q1 - q2, x2 / r02 * d) * D(q2, q1, theta))

def he_cs(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor, d=0, theta=0):
    return _he_com(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor) * \
        (jv(q1 + q2, x2 / r02 *d) * A(q2, q1, theta) - \
         phase_parity(q2) * jv(q1 - q2, x2 / r02 * d) * C(q2, q1, theta))

def ee_cc(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor, d=0, theta=0):   #M2ECC
    return _ee_com(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor) * \
        (jv(q1 + q2, x2 / r02 * d) * A(q2, q1, theta) + \
         phase_parity(q2) * jv(q1 - q2, x2 / r02 * d) * C(q2, q1, theta))

def ee_sc(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor, d=0, theta=0):
    return _ee_com(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor) * \
        (jv(q1 + q2, x2 / r02 * d) * B(q2, q1, theta) + \
         phase_parity(q2) * jv(q1 - q2, x2 / r02 * d) * -D(q2, q1, theta))

def ee_cs(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor, d=0, theta=0):
    return _ee_com(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor) * \
        (jv(q1 + q2, x2 / r02 * d) * B(q2, q1, theta) + \
         phase_parity(q2) * jv(q1 - q2, x2 / r02 * d) * D(q2, q1, theta))

def ee_ss(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor, d=0, theta=0):
    return _ee_com(r01, r02, q1, r1, q2, r2, x1, x2, norm_factor) * \
        (jv(q1 + q2, x2 / r02 * d) * -A(q2, q1, theta) + \
         phase_parity(q2) * jv(q1 - q2, x2 / r02 * d) * C(q2, q1, theta))


# %% Vectorized kernel (production path)


def _angular_factors(q1, q2, pd1, pd2, kd, theta, max_order, xp):
    """Graf translation factors, including the small-side azimuthal derivative."""
    # The centred limit of J_n(0) is a Kronecker delta. Keep q=0 doubled.
    if kd is None:
        same = q1 == q2
        factor = xp.where(same, xp.where(q2 % 2 == 0, 1.0, -1.0), 0.0)
        area = xp.where(pd1 == pd2, factor * (1 + (q1 == 0)), 0.0)
        return area, factor * (pd2 - pd1)

    # Every outer mode has one argument kc2*d. Reuse its positive-order
    # Bessel values across all radial and polarization indices of port 1.
    orders = xp.arange(max_order + 1, dtype=xp.int32)[:, None]
    table = bessel_neighbours(orders, kd, xp)[0]
    cols = xp.arange(q2.size)
    plus, minus = q1 + q2, q1 - q2
    j_sum = table[plus, cols]
    # J_{-n}=(-1)^n J_n, in addition to the outer angular parity.
    parity = xp.where(xp.where(minus < 0, q1, q2) % 2 == 0, 1.0, -1.0)
    j_diff = parity * table[xp.abs(minus), cols]
    a, b = xp.cos(plus * theta), xp.sin(plus * theta)
    c, d = xp.cos(-minus * theta), xp.sin(-minus * theta)
    same = pd1 == pd2
    sign = 2 * pd1 - 1
    area = j_sum * xp.where(same, sign * a, b) + j_diff * xp.where(same, c, sign * d)
    he = j_sum * xp.where(same, -sign * b, a) + j_diff * xp.where(same, d, -sign * c)
    return area, he


def block_vectorized(wg1, wg2, m1, m2, d=None, theta=0.0, *, cnp=np):
    """Circular aperture in a circular guide, including signed displacement."""
    if d is None:
        dx, dy = center_offset(wg1, wg2)
        d, theta = np.hypot(dx, dy), np.arctan2(dy, dx)
    r1, r2 = wg1.r, wg2.r
    orders = m1["mode_num1"]
    max_order = int(orders.max() + m2["mode_num1"].max())
    left, right = device_modes(m1, cnp), device_modes(m2, cnp)
    q1, q2 = left["mode_num1"][:, None], right["mode_num1"][None, :]
    x1, x2 = left["kc"][:, None] * r1, right["kc"][None, :] * r2
    k1, k2 = x1 / r1, x2 / r2
    norm = (left["plus_dir"] * left["norm_constant"])[:, None] * (
        right["plus_dir"] * right["norm_constant"]
    )[None, :]
    scale = cnp.where(q1 % 2 == 0, np.pi, -np.pi) * norm
    area, he = _angular_factors(
        q1,
        q2,
        left["polar_dir"][:, None],
        right["polar_dir"][None, :],
        None if d == 0 else right["kc"][None, :] * d,
        theta,
        max_order,
        cnp,
    )

    j1, dj1 = bessel_and_derivative(q1, x1, cnp)
    j2, dj2 = rim_bessel(orders, x2 * r1 / r2, cnp)
    # The coincident-cutoff branch uses the analytic Lommel limits.
    close = cnp.abs(k1 - k2) <= _KC_RTOL * k2
    denom = cnp.where(close, 1.0, k1**2 - k2**2)
    hh = cnp.where(close, (x1**2 - q1**2) * j1**2 / 2, x1**2 * x2 * j1 * dj2 / (r1 * r2) / denom)
    ee = cnp.where(close, x1**2 * dj1**2 / 2, -(k2**2) * x1 * dj1 * j2 / denom)
    te1, te2 = left["mode_type"][:, None] == 1, right["mode_type"][None, :] == 1
    return scale * cnp.where(
        te1, cnp.where(te2, hh * area, q1 * j1 * j2 * he), cnp.where(te2, 0.0, ee * area)
    )
