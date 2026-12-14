"""Device parity, tiling and cache interoperability for the coupling kernels."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import jnp_zeros, jv
from waveguides import CirWG, RecWG

import pwmma
from pwmma import gpu
from pwmma.numerics import ApertureProjections, cm, cm_lens, cm_rc
from pwmma.numerics.fields import bessel_neighbours

CPU = pwmma.Config(use_gpu=False, use_double_precision=True, nproc=1)
GPU = replace(CPU, use_gpu=True)


@pytest.fixture(scope="module")
def cp():
    if not gpu.is_gpu_ready():
        pytest.skip("CuPy device unavailable")
    return gpu.get_array_backend(True)


def _steps():
    rect = RecWG(a=0.003, b=0.002, N=19, x0=0.0003, y0=-0.0004)
    circle = CirWG(r=0.0015, N=21, x0=-0.0004, y0=0.0005)
    outer = CirWG(r=0.0042, N=37)
    box = RecWG(a=0.009, b=0.006, N=36)
    roots = jnp_zeros(1, 2)
    return [
        (rect, box),
        (rect, outer),
        (circle, box),
        (circle, outer),
        (CirWG(r=0.0039, x0=0.0012, y0=-0.0009, N=24), outer),
        (CirWG(r=0.0015, N=19), outer),
        (CirWG(r=0.0015, x0=1e-19, N=19), outer),
        (CirWG(r=outer.r * roots[0] / roots[1], N=18), outer),
        (CirWG(r=outer.r, N=15), outer),
    ]


def _blocks(cm):
    return cm if isinstance(cm, ApertureProjections) else (cm,)


@pytest.mark.parametrize("left,right", _steps())
def test_gpu_kernels_in_chain_order(cp, left, right, monkeypatch):
    transition = pwmma.Transition(left, right)
    for step in (transition, transition.swap()):
        expected = pwmma.get_coupling_matrix(step, CPU)
        # Force several tiles, including a short final tile.
        with monkeypatch.context() as patch:
            patch.setattr(cm, "_PAIR_BLOCK", 190)
            patch.setattr(cm_rc, "_CHUNK_BYTES", 600_000)
            patch.setattr(cm_lens, "_FIELD_TILE", 12_000)
            result = pwmma.get_coupling_matrix(step, GPU)
        assert isinstance(result, ApertureProjections) == isinstance(expected, ApertureProjections)
        for device, host in zip(_blocks(result), _blocks(expected), strict=True):
            assert isinstance(device, cp.ndarray) and device.dtype == np.float64
            np.testing.assert_allclose(device.get(), host, rtol=1e-11, atol=1e-12)


def test_gpu_bessel_neighbours_at_high_orders_and_small_offsets(cp):
    q = np.arange(201, dtype=np.int32)[:, None]
    z = np.array([[0.0, 1e-140, 1e-50, 1e-17, 1e-8, 0.11, 3.4, 19.0, 60.5, 110.0, 160.0]])
    actual = bessel_neighbours(cp.asarray(q), cp.asarray(z), cp)
    for shift, device in zip((0, -1, 1), actual):
        np.testing.assert_allclose(device.get(), jv(q + shift, z), atol=2e-14, rtol=0)


@pytest.mark.parametrize("lens", [False, True])
def test_gpu_cache_roundtrip(cp, lens, tmp_path, monkeypatch):
    left, right = _steps()[4 if lens else 1]
    step = pwmma.Transition(left, right)
    cache = pwmma.CacheConfig(tmp_path, coupling="readwrite")
    data = pwmma.get_coupling_matrix(step, replace(GPU, cache=cache))
    assert len(list(tmp_path.rglob("*.npy"))) == 1
    monkeypatch.setattr(
        "pwmma.coupling_matrix.calc_coupling_matrix",
        lambda *a, **k: pytest.fail("Unexpected recomputation"),
    )
    if not lens:
        fewer = CirWG(r=right.r, N=right.N - 3)
        step = pwmma.Transition(fewer, left)
        data = data[:, : fewer.N].T
    cpu_hit = pwmma.get_coupling_matrix(step, replace(CPU, cache=cache))
    gpu_hit = pwmma.get_coupling_matrix(step, replace(GPU, cache=cache))
    for orig, host, device in zip(_blocks(data), _blocks(cpu_hit), _blocks(gpu_hit), strict=True):
        assert isinstance(device, cp.ndarray) and isinstance(host, np.memmap)
        np.testing.assert_array_equal(orig.get(), host)
        np.testing.assert_array_equal(device.get(), host)


def test_device_precomputation_and_cutoff_probes(cp):
    chain = pwmma.Chain(
        [
            RecWG(a=0.007112, b=0.003556, l=0.002, N=12),
            CirWG(r=0.0042, l=0.0015, N=24),
            CirWG(r=0.0054, er=9.2, l=0.00026, N=48),
        ],
        sym=True,
    )
    host = [pwmma.get_coupling_matrix(t, CPU) for t in chain.transitions]
    device = [pwmma.get_coupling_matrix(t, GPU) for t in chain.transitions]
    expected = pwmma.cutoff_probe_frequencies(chain, 25e9, 40e9, cms=host)
    reference = pwmma.ChainSolver(chain, CPU, cms=host).smatrix_at(31e9)
    for cms in (device, [device[0], host[1]]):
        probes = pwmma.cutoff_probe_frequencies(chain, 25e9, 40e9, cms=cms)
        np.testing.assert_array_equal(probes, expected)
        for cfg in (CPU, GPU):
            actual = pwmma.ChainSolver(chain, cfg, cms=cms).smatrix_at(31e9)
            np.testing.assert_allclose(actual, reference, atol=1e-11)
    result = pwmma.analyze_energy_coupling(
        chain, [31e9], GPU, cms=device, sections=2, show_progress=False
    )
    np.testing.assert_allclose(result.sections[2].power_balance, 1.0, atol=1e-11, rtol=0)


def test_gpu_unavailable_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(gpu, "is_gpu_ready", lambda: False)
    step = pwmma.Transition(*_steps()[1])
    result = pwmma.get_coupling_matrix(step, GPU)
    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, pwmma.get_coupling_matrix(step, CPU))
