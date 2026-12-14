"""Metal-face Gram matrices from Green identities on the common aperture rim."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import roots_legendre

from ..inputs import Transition
from ..utils import PARTIAL_CIRCULAR_OVERLAP, center_offset, judge_cross_section_containment
from .fields import _mode_attr_arrays, device_modes, potential_traces


def _boundary(guide, other, lens, kmax):
    """Return x, y, outward unit normal and ds weights in guide coordinates."""
    dx, dy = center_offset(other, guide)
    if other.cross_tag == "rec":
        edges = []
        for length, nx, ny in ((other.a, 0, 1), (other.b, 1, 0)):
            t, w = roots_legendre(math.ceil(0.8 * kmax * length) + 18)
            for sign in (-1, 1):
                x = dx + other.a / 2 * (sign * nx + t * ny)
                y = dy + other.b / 2 * (sign * ny + t * nx)
                edges.append(
                    (x, y, np.full_like(t, sign * nx), np.full_like(t, sign * ny), w * length / 2)
                )
        return np.hstack(edges)

    if not lens:
        # Periodic midpoint rule, including both polarizations of every mode.
        z = kmax * other.r
        n = 2 * max(24, math.ceil(z + 5 * np.cbrt(z) + 10))
        phi = (np.arange(n) + 0.5) * (2 * np.pi / n)
        nx, ny = np.cos(phi), np.sin(phi)
        return dx + other.r * nx, dy + other.r * ny, nx, ny, np.full(n, 2 * np.pi * other.r / n)

    # The aperture boundary consists of the inside arc of each circle.
    # atan2 keeps both small and nearly complete arcs well conditioned.
    r1, r2 = guide.r, other.r
    d, axis = math.hypot(dx, dy), math.atan2(dy, dx)
    total, diff = r1 + r2, r1 - r2
    area4 = math.sqrt(max(0.0, (total - d) * (total + d) * (d - diff) * (d + diff)))
    arcs = []
    for x0, y0, r, angle, delta in ((0, 0, r1, axis, diff), (dx, dy, r2, axis + math.pi, -diff)):
        half = math.atan2(area4, d * d + delta * total)
        t, w = roots_legendre(math.ceil(2 * kmax * r * half) + 24)
        phi = angle + half * t
        nx, ny = np.cos(phi), np.sin(phi)
        arcs.append((x0 + r * nx, y0 + r * ny, nx, ny, w * r * half))
    return np.hstack(arcs)


def _gradient_overlap(f, normal, tangent, k, xn, xt, w, xp):
    """Integral of grad(f_i) dot grad(f_j) for one mode family."""
    h = (f * w) @ normal.T
    lam = k * k
    delta = lam[:, None] - lam[None, :]
    # Near equal cutoff the usual Green quotient loses precision. Use the
    # symmetrized dilation identity there, including its first-order correction.
    radius = xp.hypot(xn, xt).max()
    close = xp.abs(k[:, None] - k[None, :]) * radius < 1e-6
    a = lam[:, None] * h
    overlap = (a - a.T) / xp.where(close, 1.0, delta)
    i, j = xp.nonzero(xp.triu(close))
    # Work in small batches also for high-multiplicity rectangular spectra.
    for start in range(0, len(i), 1024):
        u, v = i[start : start + 1024], j[start : start + 1024]
        fu, fv = f[u], f[v]
        nu, nv = normal[u], normal[v]
        tu, tv = tangent[u], tangent[v]
        avg = 0.5 * (lam[u] + lam[v])[:, None]
        flux = xn * (nu * nv - tu * tv + avg * fu * fv) + xt * (tu * nv + tv * nu)
        flux += 0.25 * delta[u, v, None] * (xn * xn + xt * xt) * (fu * nv - fv * nu)
        overlap[u, v] = 0.5 * (h[u, v] + h[v, u] + (flux * w).sum(axis=1))
        overlap[v, u] = overlap[u, v]
    return overlap


def surface_gram(guide, other, *, cnp=np):
    """Return the real FP64 Gram matrix on the metal exposed to *guide*.

    Both mode indices belong to *guide*. The open part is the intersection
    of its cross section with *other*. All mode numbers refer to the original
    waveguides ordering, even in a symmetric geometry.
    """
    flag = judge_cross_section_containment(Transition(other, guide))
    if flag in (0, 2):
        return cnp.zeros((guide.N, guide.N), dtype=cnp.float64)
    modes = _mode_attr_arrays(guide)
    edges = _boundary(guide, other, flag == PARTIAL_CIRCULAR_OVERLAP, modes["kc"].max())
    x, y, nx, ny, w = map(cnp.asarray, edges)
    f, fx, fy, k = potential_traces(guide, device_modes(modes, cnp), x, y, cnp)
    normal, tangent = nx * fx + ny * fy, nx * fy - ny * fx
    xn, xt = x * nx + y * ny, y * nx - x * ny
    te, tm = (cnp.asarray(np.flatnonzero(modes["mode_type"] == kind)) for kind in (1, 0))
    gram = cnp.eye(guide.N, dtype=cnp.float64)
    for idx in (te, tm):
        if len(idx):
            gram[cnp.ix_(idx, idx)] -= _gradient_overlap(
                f[idx], normal[idx], tangent[idx], k[idx], xn, xt, w, cnp
            )
    if len(te) and len(tm):
        # e_TE = z cross grad H and e_TM = -grad F, hence the aperture
        # cross term is -integral H d_tau F. Subtract it from the identity.
        mixed = (f[te] * w) @ tangent[tm].T
        gram[cnp.ix_(te, tm)] = mixed
        gram[cnp.ix_(tm, te)] = mixed.T
    return gram
