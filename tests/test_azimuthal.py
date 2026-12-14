"""Azimuthal separation at the centre of a mirror-symmetric chain."""

from dataclasses import replace

import numpy as np
import pytest
from waveguides import CirWG, RecWG

import pwmma
from pwmma import gpu
from pwmma.numerics import center

SIGMA = 4.5e6
CPU = pwmma.Config(use_gpu=False, nproc=1, use_double_precision=True)


def _pair(nf, nc, sigma=np.inf):
    # A common nonzero offset must preserve angular orthogonality.
    pos = dict(x0=7e-6, y0=-11e-6, sigma=sigma)
    feed = CirWG(r=0.328e-3, l=0.1189e-3, N=nf, **pos)
    disk = CirWG(r=0.766e-3, l=0.0838e-3, er=5.68, N=nc, **pos)
    return feed, disk


@pytest.mark.parametrize("sigma", [np.inf, SIGMA])
def test_coaxial_center_with_offset_port_matches_full_chain(sigma):
    port = RecWG(a=0.381e-3, b=0.1905e-3, l=0, N=12, sigma=sigma)
    feed, disk = _pair(131, 281, sigma)
    cfg = replace(CPU, junction_sigma=sigma)
    half = pwmma.ChainSolver(pwmma.Chain([port, feed, disk], sym=True), cfg)
    whole = pwmma.ChainSolver(pwmma.Chain([port, feed, disk, feed, port]), cfg)
    blocks = half._center.blocks
    assert len(blocks) > 1
    assert sum(len(b.center) for b in blocks) < disk.N
    assert sum(len(b.feed) for b in blocks) == feed.N
    assert all((b.gram is None) == np.isinf(sigma) for b in blocks)
    assert whole._center is None
    f = np.array([620.02e9, 703.74e9])
    np.testing.assert_allclose(half.sweep(f), whole.sweep(f), rtol=1e-10, atol=1e-11)


def test_unmatched_feed_orders_reflect_without_transmission():
    feed, disk = _pair(213, 133)
    feed.l = 0
    half = pwmma.ChainSolver(pwmma.Chain([feed, disk], sym=True), CPU)
    orders = {m.mode_num1 for m in disk.mode_info_list}
    missing = [i for i, m in enumerate(feed.mode_info_list) if m.mode_num1 not in orders]
    assert missing and half._center.blocks
    r, _, t, _ = half.smatrix_at(640e9)
    np.testing.assert_array_equal(r[missing], np.eye(feed.N)[missing])
    np.testing.assert_array_equal(t[missing], 0)


def test_cross_order_couplings_and_offsets_retain_dense_solver():
    feed, disk = _pair(141, 257)
    chain = pwmma.Chain([feed, disk], sym=True)
    cm = pwmma.get_coupling_matrix(chain.transitions[0], CPU)
    assert pwmma.ChainSolver(chain, CPU, cms=[cm])._center.blocks
    other = next(i for i, mode in enumerate(disk.mode_info_list)
                 if mode.mode_num1 != feed.mode_info_list[0].mode_num1)
    custom = cm.copy()
    custom[0, other] = 0.05
    supplied = pwmma.ChainSolver(chain, CPU, cms=[custom])
    assert supplied._center.blocks is None
    explicit = pwmma.ChainSolver(pwmma.Chain([feed, disk, feed]), CPU, cms=[custom, custom.T])
    np.testing.assert_allclose(supplied.smatrix_at(650e9), explicit.smatrix_at(650e9),
                               rtol=1e-10, atol=1e-11)

    # Geometry alone must rule out splitting, even at a sub-tolerance offset.
    disk.x0 = np.nextafter(feed.x0, np.inf)
    assert pwmma.ChainSolver(chain, CPU, cms=[cm])._center.blocks is None


def test_small_system_stays_dense():
    solver = pwmma.ChainSolver(pwmma.Chain(_pair(18, 32), sym=True), CPU)
    assert solver._center.blocks is None


@pytest.mark.parametrize("use_gpu", [False, True], ids=["cpu", "gpu"])
@pytest.mark.parametrize("double", [False, True])
@pytest.mark.parametrize("sigma", [np.inf, SIGMA])
def test_blocks_match_dense_parity_with_cached_matrices(
        use_gpu, double, sigma, monkeypatch, tmp_path):
    if use_gpu and not gpu.is_gpu_ready():
        pytest.skip("CuPy device unavailable")
    # Exercise both dispatch paths with the same geometry, even on small CI hosts.
    chain = pwmma.Chain(_pair(61, 157, sigma), sym=True)
    cfg = replace(CPU, use_gpu=use_gpu, use_double_precision=double, junction_sigma=sigma,
                  cache=pwmma.CacheConfig(tmp_path, coupling="readwrite", surface_loss="readwrite"))
    limit = "_MIN_GPU_SIZE" if use_gpu else "_MIN_CPU_SIZE"
    monkeypatch.setattr(center, limit, 1000)
    dense = pwmma.ChainSolver(chain, cfg)
    monkeypatch.setattr(center, limit, 0)
    split = pwmma.ChainSolver(chain, cfg)
    assert dense._center.blocks is None
    assert split._center.blocks
    for block in split._center.blocks:
        assert isinstance(block.coupling, split._cnp.ndarray)
        if block.gram is not None:
            assert isinstance(block.gram, split._cnp.ndarray)
    f = np.array([607e9, 650e9])
    actual = split.sweep(f)
    assert actual[0].dtype == (np.complex128 if double else np.complex64)
    tol = 1e-11 if double else 3e-5
    np.testing.assert_allclose(actual, dense.sweep(f), rtol=tol, atol=tol)
