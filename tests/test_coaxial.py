"""Batched azimuthal cascades and mirror loads against the dense solver."""

from dataclasses import replace

import numpy as np
import pytest
from waveguides import CirWG, RecWG

import pwmma
from pwmma import gpu
from pwmma.numerics import coaxial

SIGMA = 4.5e6
CPU = pwmma.Config(nproc=1, use_gpu=False, use_double_precision=True)
FREQS = np.array([637e9, 687e9])


def _chain(sym):
    # Unequal truncations leave some orders absent in intermediate sections.
    port = RecWG(a=381e-6, b=190.5e-6, N=14, l=25e-6, sigma=SIGMA)
    guides = [
        CirWG(r=r * 1e-6, l=length * 1e-6, N=n, er=er, sigma=SIGMA)
        for r, length, n, er in [
            (310, 120, 22, 1),
            (470, 100, 43, 1),
            (390, 93, 21, 1),
            (390, 111, 33, 2),
            (560, 120, 47, 1),
            (766, 84, 60, 5.68),
        ]
    ]
    return pwmma.Chain([port, *guides], sym=sym)


def _compare(chain, cfg, monkeypatch, cms=None):
    limit = "_MIN_GPU_SIZE" if cfg.use_gpu else "_MIN_CPU_SIZE"
    monkeypatch.setattr(coaxial, limit, 10000)
    dense = pwmma.ChainSolver(chain, cfg, cms=cms)
    assert not dense._runs and dense._center_run is None
    expected = dense.sweep(FREQS)
    monkeypatch.setattr(coaxial, limit, 1)
    batched = pwmma.ChainSolver(chain, cfg, cms=cms)
    actual = batched.sweep(FREQS)
    single = batched.smatrix_at(FREQS[0])
    tol = 1e-11 if cfg.use_double_precision else 5e-5
    for a, b, c in zip(actual, expected, single):
        assert a.dtype == (np.complex128 if cfg.use_double_precision else np.complex64)
        np.testing.assert_allclose(a, b, atol=tol, rtol=tol)
        np.testing.assert_allclose(c, b[0], atol=tol, rtol=tol)
    return batched


@pytest.mark.parametrize("sym", [False, True])
@pytest.mark.parametrize("mode", [0, "all"])
@pytest.mark.parametrize("use_gpu", [False, True])
@pytest.mark.parametrize("double", [False, True])
def test_long_run_with_contraction_equal_radii_and_loss(monkeypatch, sym, mode, use_gpu, double):
    if use_gpu and not gpu.is_gpu_ready():
        pytest.skip("CuPy device unavailable")
    cfg = replace(
        CPU,
        use_gpu=use_gpu,
        use_double_precision=double,
        excitation_mode=mode,
        junction_sigma=[SIGMA, None, SIGMA, SIGMA, 2e7, SIGMA],
    )
    solver = _compare(_chain(sym), cfg, monkeypatch)
    run = solver._center_run if sym else solver._runs[1]
    assert (run.start, run.stop) == (1, 6)
    for cm, gram, _ in run.steps:
        assert isinstance(cm, solver._cnp.ndarray)
        assert gram is None or isinstance(gram, solver._cnp.ndarray)


@pytest.mark.parametrize("sym", [False, True])
def test_multiple_runs_separated_by_mixing_junctions(monkeypatch, sym):
    port, a, b, c, d, e, f = _chain(sym).wgs
    c.x0 = d.x0 = 8e-6
    chain = pwmma.Chain([a, b, c, d, port, e, f], sym=sym)
    cfg = replace(CPU, excitation_mode=0, junction_sigma=SIGMA)
    solver = _compare(chain, cfg, monkeypatch)
    assert solver._basis is chain
    assert set(solver._runs) == ({0, 2} if sym else {0, 2, 5})
    assert solver._runs[0].stop == 1 and solver._runs[2].stop == 3
    if sym:
        assert solver._center is not None


@pytest.mark.parametrize("sigma", [None, SIGMA])
def test_all_circular_run_from_external_port_to_center_contraction(monkeypatch, sigma):
    _, a, b, c, *_ = _chain(True).wgs
    chain = pwmma.Chain([a, b, c], sym=True)
    solver = _compare(chain, replace(CPU, junction_sigma=sigma), monkeypatch)
    assert solver._center_run.start == 0 and solver._center_run.stop == 2


def test_supplied_cross_order_matrix_splits_run(monkeypatch):
    chain = _chain(False)
    cms = [pwmma.get_coupling_matrix(t, CPU) for t in chain.transitions]
    cms[3][0, 2] = 0.01
    solver = _compare(chain, CPU, monkeypatch, cms)
    assert [(r.start, r.stop) for r in solver._runs.values()] == [(1, 3), (4, 6)]


def test_zero_length_pec_center_keeps_pole_handling(monkeypatch):
    _, a, b, *_, disk = _chain(True).wgs
    disk.l = 0
    solver = _compare(pwmma.Chain([a, b, disk], sym=True), CPU, monkeypatch)
    assert solver._center_run is None and solver._center is not None
    assert solver._runs[0].stop == 1
