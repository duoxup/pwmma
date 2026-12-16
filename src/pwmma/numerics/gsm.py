#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jan 17 17:35:17 2026

@author: duoxup
"""

import numpy as np

from .cm_lens import ApertureProjections


def _apply_left_port_propagation_to_SB(SB, p_int, cnp=np):
    """
    Shift SB's left port reference plane by a propagation segment with one-way factor P.

    If p_int is 1D: treat P = diag(p_int) (diagonal, per-mode propagation).
    A 2D p_int is a general matrix for a single network, or a batch of
    diagonal factors if the GSM blocks carry a leading order axis.

    Transformation:
      B11' = P B11 P
      B12' = P B12
      B21' = B21 P
      B22' = B22
    """
    B11, B12, B21, B22 = SB
    B11 = cnp.asarray(B11)
    B12 = cnp.asarray(B12)
    B21 = cnp.asarray(B21)
    B22 = cnp.asarray(B22)

    P = cnp.asarray(p_int)

    if P.ndim == 1 or (P.ndim == 2 and B11.ndim == 3):
        # One diagonal propagator per network, including batches of orders.
        p = P
        B11p = (p[..., :, None] * B11) * p[..., None, :]
        B12p = p[..., :, None] * B12
        B21p = B21 * p[..., None, :]
        B22p = B22
    elif P.ndim == 2:
        # general matrix P
        B11p = P @ B11 @ P
        B12p = P @ B12
        B21p = B21 @ P
        B22p = B22
    else:
        raise ValueError("p_int must be a 1D vector or a 2D matrix.")

    return B11p, B12p, B21p, B22p



def _add_wall_term(matrix, inv_sqrt_z, gram, surface_impedance):
    """Add the dimensionless end-face impedance in the internal wave convention."""
    # The solver conjugates the assembled junction before cascading. The user
    # supplies Zs for exp(+j omega t), so the internal solve must use Zs*.
    scale = surface_impedance.conjugate() * inv_sqrt_z[..., :, None]
    matrix += scale * gram * inv_sqrt_z[..., None, :]


def _normalized_coupling(cm, zs, zl, cnp):
    """Return H and the large-port normalization used by the wall term."""
    inv = 1 / cnp.sqrt(zl)
    return cnp.sqrt(zs)[..., :, None] * cm * inv[..., None, :], inv


def _large_side_kernel(cm, zs, zl, gram, surface_impedance, cnp, identity=None):
    h, inv = _normalized_coupling(cm, zs, zl, cnp)
    kernel = h.swapaxes(-1, -2) @ h
    if identity is not None:
        kernel += identity
    if gram is not None:
        _add_wall_term(kernel, inv, gram, surface_impedance)
    return h, kernel


def calc_scattering_matrix_sl_elim_l(Csl, zs, zl, *, cnp, dtype, conjugate_output=True,
                                     gram=None, surface_impedance=0j):
    """Eliminate the large-port current, including its metal-face boundary.

    H = sqrt(Zs_port) C / sqrt(Zl_port). With u = (b_l - a_l)/2,
    (I + H.T H + Q) u = H.T a_s - a_l and b_s = a_s - 2 H u.
    Q is the normalized surface impedance. Transpose is bilinear here.
    """
    ns, nl = Csl.shape[-2:]
    eye = cnp.eye(nl, dtype=dtype)
    h, a = _large_side_kernel(Csl, zs, zl, gram, surface_impedance, cnp, identity=eye)

    # All columns of the inverse action are needed for S_ll. Reciprocity
    # gives S_ls by transposition without a second wide right-hand side.
    x = cnp.linalg.solve(a, cnp.broadcast_to(eye, a.shape) if a.ndim > 2 else eye)
    s_sl = 2 * (h @ x)
    s_ss = cnp.eye(ns, dtype=dtype) - s_sl @ h.swapaxes(-1, -2)
    s_ll = eye - 2 * x
    if conjugate_output:
        s_ss, s_sl, s_ll = s_ss.conj(), s_sl.conj(), s_ll.conj()
    return s_ss, s_sl, s_sl.swapaxes(-1, -2), s_ll


def loaded_expansion(cm, zs, zl, load, *, cnp, gram, surface_impedance):
    """Solve batched expansions with dense loads in the internal wave convention.

    For a general load L, I-L must multiply the current on the left before
    projection through H. The two mirror parities share H and the kernel.
    """
    h, kernel = _large_side_kernel(cm, zs, zl, gram, surface_impedance, cnp)
    eye = cnp.eye(h.shape[-1], dtype=h.dtype)
    diff = eye - load
    system = eye + load + kernel @ diff
    rhs = cnp.broadcast_to(h.swapaxes(-1, -2), system.shape[:-1] + (h.shape[-2],))
    u = cnp.linalg.solve(system, rhs)
    return cnp.eye(h.shape[-2], dtype=h.dtype) - 2 * (h @ (diff @ u))


def calc_center_reflections(cm, zs, zl, p, *, cnp, gram=None, surface_impedance=0j):
    """Even and odd reflections of an expansion into a mirror-symmetric centre.

    The load seen at the step is +/- the propagation factor over the full
    centre length. Work in the same conjugated convention as the junction GSM.
    Only the small-port incident modes are needed as right-hand sides.
    """
    ns, nl = cm.shape
    h, inv = _normalized_coupling(cm, zs, zl, cnp)
    p = p.conj()
    eye = cnp.eye(ns, dtype=h.dtype)

    # For a PEC step, eliminate the diagonal centre load on the small side.
    # Keep the undivided equations if either parity has a small denominator.
    pole_tol = np.sqrt(np.finfo(h.real.dtype).eps)
    if gram is None and ns < nl and cnp.all(cnp.abs(1 - p * p) > pole_tol):
        def small_side(load):
            ratio = (1 - load) / (1 + load)
            system = eye + (h * ratio[None, :]) @ h.T
            return (2 * cnp.linalg.solve(system, eye) - eye).conj()

        return small_side(p), small_side(-p)

    kernel = h.T @ h
    if gram is not None:
        _add_wall_term(kernel, inv, gram, surface_impedance)
    diag = cnp.arange(nl)

    def large_side(load):
        # [(I + L) + (H.T H + Q)(I - L)] U = H.T
        scale = 1 - load
        system = kernel * scale[None, :]
        system[diag, diag] += 1 + load
        if gram is None and cnp.any(load == -1):
            # At an exact PEC pole (e.g. zero centre length), uncoupled
            # centre currents can be undetermined. Only H (I - L) U is needed.
            u = cnp.linalg.lstsq(system, h.T, rcond=None)[0]
        else:
            u = cnp.linalg.solve(system, h.T)
        return (eye - 2 * (h @ (scale[:, None] * u))).conj()

    return large_side(p), large_side(-p)


def calc_scattering_matrix_sl_elim_s(Csl, zs, zl, *,
                                     cnp, dtype, conjugate_output=True):
    """
    s-side elimination, ONE solve:
      Solve (I + K_s) * [S_ss, (1/2)S_sl, B^{-1}] = [I - K_s, H, I]
    then back out S_ls, S_ll via matrix products.

    Inputs:
      C_sl  : (Ns, Nl)
      zarr_s: (Ns,)
      zarr_l: (Nl,)

    Outputs:
      S_ss: (Nl, Nl)
      S_sl: (Nl, Ns)
      S_ls: (Ns, Nl)
      S_ll: (Ns, Ns)
    """
    ns, nl = Csl.shape

    Ds = cnp.sqrt(zs)          # Z_s^{1/2}
    Dl = cnp.sqrt(zl)          # Z_l^{1/2}
    Dl_inv = 1.0 / Dl          # Z_l^{-1/2}

    Cls = Csl.T  # (Nl, Ns)

    G = (Dl_inv[:, None] * Cls) * Ds[None, :]
    H = (Ds[:, None] * Csl) * Dl_inv[None, :]

    # K_s = H @ G (Ns x Ns)
    K = H @ G

    Il = cnp.eye(nl, dtype=dtype)
    Is = cnp.eye(ns, dtype=dtype)

    B = Is + K

    # One solve with a wide RHS:
    # RHS = [I - K, H, I]
    RHS = cnp.concatenate([Is - K, H, Is], axis=1)  # (Ns, 2Ns + Nl)
    SOL = cnp.linalg.solve(B, RHS)

    S_ss = SOL[:, :ns]
    YH = SOL[:, ns:ns + nl]         # B^{-1} H
    Binv = SOL[:, ns + nl:]         # B^{-1}

    S_sl = 2.0 * YH
    S_ls = 2.0 * (G @ Binv)
    S_ll = -Il + 2.0 * (G @ YH)

    if conjugate_output:
        S_ss = S_ss.conj()
        S_sl = S_sl.conj()
        S_ls = S_ls.conj()
        S_ll = S_ll.conj()

    return S_ss, S_sl, S_ls, S_ll


def _lens_with_loss(w, zs, zl, grams, impedance, cnp, dtype):
    """Eliminate the common aperture field with a separate load on each side."""
    # (I+Q)(a-b) + W e = 2a, W.T (a-b) = 0. X=(I+Q)^-1 is block diagonal.
    n = len(zs)
    x_blocks = []
    projected = []
    for z, gram, rows in zip((zs, zl), grams, (w[:n], w[n:])):
        eye = cnp.eye(len(z), dtype=dtype)
        a = eye.copy()
        _add_wall_term(a, 1 / cnp.sqrt(z), gram, impedance)
        x = cnp.linalg.solve(a, eye)
        x_blocks.append(x)
        projected.append(x @ rows)
    u = cnp.vstack(projected)
    s = 2 * u @ cnp.linalg.solve(w.T @ u, u.T)
    s[:n, :n] -= 2 * x_blocks[0]
    s[n:, n:] -= 2 * x_blocks[1]
    s += cnp.eye(len(s), dtype=dtype)
    return s


def calc_scattering_matrix(Csl, zs, zl, *, cnp, dtype, conjugate_output=True,
                           face_grams=None, surface_impedance=0j):
    """Assemble a contained step (small first) or a shared lens in port order."""
    lossy = face_grams is not None and surface_impedance != 0
    if not isinstance(Csl, ApertureProjections):
        if lossy:
            return calc_scattering_matrix_sl_elim_l(
                Csl, zs, zl, cnp=cnp, dtype=dtype, conjugate_output=conjugate_output,
                gram=face_grams[1], surface_impedance=surface_impedance)
        return calc_scattering_matrix_sl_elim_s(
            Csl, zs, zl, cnp=cnp, dtype=dtype, conjugate_output=conjugate_output)

    z = cnp.concatenate((zs, zl)).astype(dtype, copy=False)
    w = cnp.vstack(Csl).astype(dtype, copy=False) / cnp.sqrt(z)[:, None]
    if lossy:
        s = _lens_with_loss(w, zs, zl, face_grams, surface_impedance, cnp, dtype)
    else:
        s = 2 * w @ cnp.linalg.solve(w.T @ w, w.T) - cnp.eye(len(z), dtype=dtype)
    if conjugate_output:
        s = s.conj()
    n = len(zs)
    return s[:n, :n], s[:n, n:], s[n:, :n], s[n:, n:]


def calc_transition_scattering_matrix(cm, zarr1, zarr2, *, is_contraction,
                                      cnp, dtype, conjugate_output=True,
                                      face_grams=None, surface_impedance=0j):
    """Single-transition S-matrix in chain order (port 1 = wg1, port 2 = wg2).

    A shared lens already has separate left/right projections in chain order.
    For contained steps, ``cm`` is the matrix from ``get_coupling_matrix``: its
    rows index wg1 and its columns index wg2. ``calc_scattering_matrix`` is not
    orientation independent — its derivation assumes the rows are the
    small/aperture side (the C->0 limit gives S_ss -> +I but S_ll -> -I, so the
    two sides carry different boundary conditions). For an expansion (wg1 the
    smaller side) the chain orientation already satisfies that, so we call it
    directly. For a contraction (wg1 the larger side) we solve in the
    small->large orientation instead (``cm.T`` with the impedances swapped) and
    relabel the four blocks back to chain order.
    """
    if is_contraction:
        s_ss, s_sl, s_ls, s_ll = calc_scattering_matrix(
            cm.T, zarr2, zarr1, cnp=cnp, dtype=dtype,
            face_grams=None if face_grams is None else face_grams[::-1],
            surface_impedance=surface_impedance, conjugate_output=conjugate_output)
        return s_ll, s_ls, s_sl, s_ss
    return calc_scattering_matrix(
        cm, zarr1, zarr2, cnp=cnp, dtype=dtype, face_grams=face_grams,
        surface_impedance=surface_impedance, conjugate_output=conjugate_output)


def loaded_reflection(s, load, *, cnp):
    """Reflection seen at port 1 with a diagonal or dense load at port 2."""
    s11, s12, s21, s22 = s
    if load.ndim == 1:
        feedback = load[:, None] * s22
        rhs = load[:, None] * s21
    else:
        feedback = load @ s22
        rhs = load @ s21
    return s11 + s12 @ cnp.linalg.solve(cnp.eye(s22.shape[-1], dtype=s22.dtype) - feedback, rhs)


def apply_propagation_factors_to_smatrix(
    S_ss, S_sl, S_ls, S_ll,
    p_s, p_l, *,
    cnp
):
    """
    Apply one-way modal propagation factors to shift S-matrix reference planes.

    Given one-way factors:
      p_l[m] = exp(-gamma_l[m] * L_l)
      p_s[n] = exp(-gamma_s[n] * L_s)

    Block-wise transformation:
      S_ll' = D_l S_ll D_l
      S_ls' = D_l S_ls D_s
      S_sl' = D_s S_sl D_l
      S_ss' = D_s S_ss D_s
    where D_l = diag(p_l), D_s = diag(p_s).
    """

    # Apply diagonal scaling without forming diag matrices
    S_ll_p = (p_l[:, None] * S_ll) * p_l[None, :]
    S_ls_p = (p_l[:, None] * S_ls) * p_s[None, :]
    S_sl_p = (p_s[:, None] * S_sl) * p_l[None, :]
    S_ss_p = (p_s[:, None] * S_ss) * p_s[None, :]

    return S_ss_p, S_sl_p, S_ls_p, S_ll_p

def cascade_generalized_scattering_matrice(SA, SB, *, p_int=None, cnp=np):
    """
    Cascade two generalized scattering matrices using Redheffer star product,
    with an optional inserted waveguide propagation segment between them.

    Excitations from both external ports share one internal linear solve.
    The two networks need not be reciprocal or mirror images of each other.

    Topology:
      [port-1] -- A -- (internal connection) -- [optional propagation] -- B -- [port-2]

    SA = (A11, A12, A21, A22)
    SB = (B11, B12, B21, B22)

    Optional:
      p_int:
        - None: direct connection
        - 1D array (n_int,): per-mode one-way propagation factor p (P=diag(p))
        - 2D array (n_int, n_int): general propagation matrix P for a single GSM
        - 2D array (orders, n_int): diagonal factors for a batch of GSMs

    Returns:
      S_total = (S11, S12, S21, S22)
    """
    A11, A12, A21, A22 = SA
    B11, B12, B21, B22 = SB

    A11 = cnp.asarray(A11)
    A12 = cnp.asarray(A12)
    A21 = cnp.asarray(A21)
    A22 = cnp.asarray(A22)

    B11 = cnp.asarray(B11)
    B12 = cnp.asarray(B12)
    B21 = cnp.asarray(B21)
    B22 = cnp.asarray(B22)

    # Apply inserted propagation by shifting SB's left port reference plane
    if p_int is not None:
        B11, B12, B21, B22 = _apply_left_port_propagation_to_SB((B11, B12, B21, B22), p_int, cnp=cnp)

    # Internal port dimension consistency check (lightweight)
    n_int = A22.shape[-1]
    if B11.shape[-1] != n_int:
        raise ValueError(f"Internal port size mismatch: A22 is {A22.shape}, B11 is {B11.shape}")

    # Internal waves incident on A and B satisfy
    # u = B11 v + B12 a_right,  v = A21 a_left + A22 u.
    # Eliminate v and solve for u = X a_left + Y a_right in one factorization.
    rhs = cnp.concatenate((B11 @ A21, B12), axis=-1)
    response = cnp.linalg.solve(cnp.eye(n_int, dtype=A22.dtype) - B11 @ A22, rhs)
    n_left = A21.shape[-1]
    X, Y = response[..., :n_left], response[..., n_left:]

    S11 = A11 + A12 @ X
    S12 = A12 @ Y
    S21 = B21 @ (A21 + A22 @ X)
    S22 = B22 + B21 @ (A22 @ Y)

    return S11, S12, S21, S22
