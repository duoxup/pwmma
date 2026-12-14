"""Shared modal data, Bessel functions and transverse potential gradients."""

import numpy as np
from scipy.special import jv


def _mode_attr_arrays(wg):
    """Per-mode attributes as parallel 1-D numpy arrays — the O(N) "extract
    once" step for the vectorized path. Reads named attributes off
    ``wg.mode_info_list`` (does not depend on ``mode_info_array`` column order).
    """
    mi = wg.mode_info_list
    n = len(mi)
    return {
        "mode_type": np.fromiter((m.mode_type for m in mi), dtype=int, count=n),
        "polar_dir": np.fromiter((m.polar_dir for m in mi), dtype=int, count=n),
        "mode_num1": np.fromiter((m.mode_num1 for m in mi), dtype=int, count=n),
        "mode_num2": np.fromiter((m.mode_num2 for m in mi), dtype=int, count=n),
        "kc": np.fromiter((m.kc for m in mi), dtype=float, count=n),
        "norm_constant": np.fromiter((m.norm_constant for m in mi), dtype=float, count=n),
        "plus_dir": np.fromiter((m.plus_dir for m in mi), dtype=float, count=n),
    }


def device_modes(modes, xp):
    """Transfer only the one-dimensional mode attributes."""
    if xp is np:
        return modes
    return {key: xp.asarray(value) for key, value in modes.items()}


def bessel_neighbours(q, z, xp):
    """J_q(z) and both neighbours for nonnegative integer orders and arguments.

    CUDA jn can overflow internally for high orders at very small displacements.
    Use Miller's backward recurrence with even-order normalization. Start well
    beyond the turning point, where the remaining terms are below FP64 noise.
    """
    if xp is np:
        return jv(q, z), jv(q - 1, z), jv(q + 1, z)
    return xp.ElementwiseKernel(
        "int32 q, float64 z",
        "float64 j, float64 jm, float64 jp",
        r"""
        j = jm = jp = 0.;
        if (z < 1.e-100) {
            // Keep J1 as well, even for effectively concentric guides.
            if (q == 0) { j = 1.; jm = -0.5*z; jp = 0.5*z; }
            if (q == 1) { j = 0.5*z; jm = 1.; }
            if (q == 2) jm = 0.5*z;
        } else {
            int top = int(z + 18. + 9.*cbrt(z));
            if (q <= top + 1) {
                double cur = 1., next = 0., sum = 0., scale = 2./z;
                for (int h = top; h >= 0; --h) {
                    if (fabs(cur) > 1.e140) {
                        cur *= 1.e-140; next *= 1.e-140; sum *= 1.e-140;
                        j *= 1.e-140; jm *= 1.e-140; jp *= 1.e-140;
                    }
                    if (h == q) j = cur;
                    if (h == q-1) jm = cur;
                    if (h == q+1) jp = cur;
                    if (!(h & 1)) sum += h ? 2.*cur : cur;
                    double prev = (scale*h)*cur - next;
                    next = cur;
                    cur = prev;
                }
                j /= sum; jp /= sum;
                jm = q ? jm/sum : -jp;
            }
        }
        """,
        "pwmma_miller_neighbours",
    )(q.astype(xp.int32, copy=False), z)


def bessel_and_derivative(q, z, xp):
    j, jm, jp = bessel_neighbours(q, z, xp)
    return j, (jm - jp) * 0.5


def rim_bessel(orders, z, xp):
    """Evaluate once per distinct inner azimuthal order, then gather by mode."""
    unique, row = np.unique(orders, return_inverse=True)
    j, dj = bessel_and_derivative(xp.asarray(unique)[:, None], z, xp)
    row = xp.asarray(row)
    return j[row], dj[row]


def potential_traces(guide, modes, x, y, xp):
    """Scalar potentials, Cartesian derivatives and physical cutoff wavenumbers."""
    m = modes["mode_num1"][:, None]
    norm = (modes["norm_constant"] * modes["plus_dir"])[:, None]
    if guide.cross_tag == "rec":
        kx = m * np.pi / guide.a
        ky = modes["mode_num2"][:, None] * np.pi / guide.b
        X, Y = kx * (x + guide.a / 2), ky * (y + guide.b / 2)
        cx, cy, sx, sy = xp.cos(X), xp.cos(Y), xp.sin(X), xp.sin(Y)
        te = modes["mode_type"][:, None] == 1
        f = norm * xp.where(te, cx * cy, sx * sy)
        fx = norm * kx * xp.where(te, -sx * cy, cx * sy)
        fy = norm * ky * xp.where(te, -cx * sy, sx * cy)
        return f, fx, fy, xp.hypot(kx, ky).ravel()

    # Remove the TM sorting tie-break used by waveguides. The physical fields
    # and the Helmholtz eigenvalues must refer to the same Bessel zeros.
    k = modes["kc"] / xp.where(modes["mode_type"] == 1, 1.0, 1.0 + 1e-12)
    phi = xp.arctan2(y, x)
    co, si = xp.cos(m * phi), xp.sin(m * phi)
    cosine = modes["polar_dir"][:, None] == 1
    az = xp.where(cosine, co, si)
    daz = xp.where(cosine, -si, co)
    j, jm, jp = bessel_neighbours(m, k[:, None] * xp.hypot(x, y), xp)
    f = norm * j * az
    fr = 0.5 * norm * k[:, None] * (jm - jp) * az
    ft = 0.5 * norm * k[:, None] * (jm + jp) * daz
    c, s = xp.cos(phi), xp.sin(phi)
    return f, c * fr - s * ft, s * fr + c * ft, k
