"""Longitudinal parity against an explicit two-sided waveguide chain."""

from unittest.mock import patch

import numpy as np
import pytest
from waveguides import CirWG, RecWG

import pwmma
from pwmma import gpu
from pwmma.numerics.gsm import (
    calc_center_reflections,
    calc_transition_scattering_matrix,
    cascade_generalized_scattering_matrice,
)

SIGMA = 4.5e6


def _guides(kind, sigma):
    port = RecWG(a=7.112e-3, b=3.556e-3, l=1e-3, N=8, x0=0.1e-3, sigma=sigma)
    feed = CirWG(r=4.2e-3, l=1.5e-3, N=18, y0=-0.1e-3, sigma=sigma)
    disk = CirWG(r=5.4e-3, er=9.2, l=0.26e-3, N=32, x0=-0.25e-3, sigma=sigma)
    if kind == "expansion":
        return [port, feed, disk]
    if kind == "contraction":
        return [port, disk, feed]
    if kind == "lens":
        return [port, feed, CirWG(r=4.1e-3, l=0.4e-3, N=22, x0=0.8e-3, sigma=sigma)]
    if kind == "long":
        return [port, feed, port, disk]
    raise ValueError(kind)


@pytest.mark.parametrize("kind", ["expansion", "contraction", "lens", "long"])
@pytest.mark.parametrize("sigma", [np.inf, SIGMA])
def test_parity_matches_explicit_mirror(kind, sigma):
    guides = _guides(kind, sigma)
    cfg = pwmma.Config(nproc=1, use_gpu=False, use_double_precision=True, junction_sigma=sigma)
    half = pwmma.ChainSolver(pwmma.Chain(guides, sym=True), cfg)
    whole = pwmma.ChainSolver(pwmma.Chain(guides + guides[-2::-1]), cfg)
    frequencies = np.array([29.2e9, 33.3e9])
    actual = half.sweep(frequencies)
    expected = whole.sweep(frequencies)
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)
    single = half.smatrix_at(frequencies[0])
    for a, b in zip(single, reversed(single), strict=True):
        np.testing.assert_array_equal(a, b)
        assert not np.shares_memory(a, b)


@pytest.mark.parametrize("lossy", [False, True])
def test_center_solves_only_for_feed_incidence(lossy):
    feed, disk = _guides("expansion", SIGMA)[1:]
    cfg = pwmma.Config(nproc=1, use_gpu=False, use_double_precision=True,
                       junction_sigma=SIGMA if lossy else None)
    solver = pwmma.ChainSolver(pwmma.Chain([feed, disk], sym=True), cfg)
    with patch.object(np.linalg, "solve", wraps=np.linalg.solve) as solve:
        solver.smatrix_at(31e9)
    n = disk.N if lossy else feed.N
    assert solve.call_count == 2
    for call in solve.call_args_list:
        system, rhs = call.args
        assert system.shape == (n, n)
        assert rhs.shape == (n, feed.N)


def test_uniform_guide_includes_the_center_length_once():
    from waveguides.heavy_computation import propagation_factor_array

    port = CirWG(r=4.2e-3, l=0.15e-3, N=12, sigma=SIGMA)
    center = CirWG(r=port.r, l=0.4e-3, N=port.N, sigma=SIGMA)
    full = CirWG(r=port.r, l=2 * port.l + center.l, N=port.N, sigma=SIGMA)
    cfg = pwmma.Config(nproc=1, use_gpu=False, use_double_precision=True, junction_sigma=SIGMA)
    solver = pwmma.ChainSolver(pwmma.Chain([port, center], sym=True), cfg)
    r, _, t, _ = solver.smatrix_at(30e9)
    np.testing.assert_allclose(r, 0, atol=1e-13)
    np.testing.assert_allclose(t, np.diag(propagation_factor_array(full, 30e9)[0]), atol=1e-13)


def test_pec_load_poles_and_evanescent_modes():
    # Each parity has a zero denominator in the reduced PEC equations.
    p = np.array([1, -1, 0.31j, 0], dtype=complex)
    z1 = np.array([2, 3j])
    z2 = np.array([3, 2, 1j, 2j])
    cm = np.array([[0.8, 0.1, 0.2, 0.1], [0.2, 0.7, 0.1, 0.3]])
    step = calc_transition_scattering_matrix(
        cm, z1, z2, is_contraction=False, cnp=np, dtype=np.complex128)
    ref = cascade_generalized_scattering_matrice(step, reversed(step), p_int=p)
    even, odd = calc_center_reflections(cm, z1, z2, p, cnp=np)
    np.testing.assert_allclose(even, ref[0] + ref[2], atol=1e-13)
    np.testing.assert_allclose(odd, ref[0] - ref[2], atol=1e-13)


@pytest.mark.parametrize("use_gpu", [False, True], ids=["cpu", "gpu"])
def test_zero_length_pec_expansion_is_a_through(use_gpu):
    if use_gpu and not gpu.is_gpu_ready():
        pytest.skip("CuPy device unavailable")
    port, feed, _ = _guides("expansion", np.inf)
    port.l = feed.l = 0
    cfg = pwmma.Config(nproc=1, use_gpu=use_gpu, use_double_precision=True)
    solver = pwmma.ChainSolver(pwmma.Chain([port, feed], sym=True), cfg)
    r, t, _, _ = solver.smatrix_at(30e9)
    np.testing.assert_allclose(r, 0, atol=1e-12)
    np.testing.assert_allclose(t, np.eye(port.N), atol=1e-12)


@pytest.mark.parametrize("double", [False, True])
@pytest.mark.parametrize("sigma", [np.inf, SIGMA])
def test_gpu_parity_against_explicit_cpu(double, sigma):
    if not gpu.is_gpu_ready():
        pytest.skip("CuPy device unavailable")
    guides = _guides("expansion", sigma)
    cpu = pwmma.Config(nproc=1, use_gpu=False, use_double_precision=True, junction_sigma=sigma)
    device = pwmma.Config(nproc=1, use_gpu=True, use_double_precision=double, junction_sigma=sigma)
    expected = pwmma.ChainSolver(pwmma.Chain(guides + guides[-2::-1]), cpu).smatrix_at(30e9)
    solver = pwmma.ChainSolver(pwmma.Chain(guides, sym=True), device)
    actual = solver.smatrix_at(30e9)
    assert solver._cnp is not np
    tol = 2e-11 if double else 3e-5
    for block, ref in zip(actual, expected, strict=True):
        assert block.dtype == (np.complex128 if double else np.complex64)
        np.testing.assert_allclose(block, ref, atol=tol, rtol=tol)
