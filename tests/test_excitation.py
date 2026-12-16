"""First-mode S-parameters keep physical row indices in both directions."""

from dataclasses import replace

import numpy as np
import pytest
from waveguides import CirWG, RecWG

import pwmma

SIGMA = 4.5e6
CPU = pwmma.Config(nproc=1, use_gpu=False, use_double_precision=True, junction_sigma=SIGMA)
FIRST = replace(CPU, excitation_mode=0)
FREQS = np.array([615e9, 703.74e9])


def _guides():
    pos = dict(x0=3e-6, y0=-7e-6, sigma=SIGMA)
    port = RecWG(a=381e-6, b=190.5e-6, l=10e-6, N=26, **pos)
    tall = RecWG(a=190.5e-6, b=381e-6, l=20e-6, N=29, **pos)
    feed = CirWG(r=328e-6, l=118.9e-6, N=39, **pos)
    disk = CirWG(r=766e-6, l=83.8e-6, er=5.68, N=62, **pos)
    return port, tall, feed, disk


@pytest.mark.parametrize("invalid", [1, -1, None, False, 0.0, "0", "both"])
def test_config_rejects_other_excitations(invalid):
    with pytest.raises(ValueError, match="excitation_mode"):
        pwmma.Config(excitation_mode=invalid)


@pytest.mark.parametrize(
    "indices,sym",
    [
        ([0, 2, 3], True),
        ([1, 2, 3], True),
        ([2, 3], True),
        ([0, 2], False),
        ([0, 2, 3, 2, 1], False),
        ([2, 3, 2], False),
    ],
)
def test_first_columns_follow_actual_port_modes(indices, sym):
    guides = _guides()
    chain = pwmma.Chain([guides[i] for i in indices], sym=sym)
    original = [w.mode_info_list for w in chain.wgs]
    # Warm the waveguides modal arrays on the full chain before copying it.
    expected = pwmma.calc_spars_of_wgchain(chain, FREQS, CPU, show_progress=False)
    solver = pwmma.ChainSolver(chain, FIRST)
    assert solver.chain is chain and all(a.N < b.N for a, b in zip(solver._basis.wgs, chain.wgs))
    for w, modes in zip(chain.wgs, original):
        assert w.mode_info_list is modes and w.N == len(modes)
    actual = solver.sweep(FREQS)
    single = solver.smatrix_at(FREQS[0])
    for a, b, c in zip(actual, expected, single):
        assert a.shape == (*b.shape[:2], 1)
        np.testing.assert_allclose(a, b[..., :1], atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(c, a[0], atol=1e-11, rtol=1e-11)


def test_eccentric_and_supplied_cross_sector_coupling_keep_full_basis():
    port, _, feed, disk = _guides()
    port.x0 += 27e-6
    chain = pwmma.Chain([port, feed, disk], sym=True)
    pair = pwmma.Chain([feed, disk], sym=True)
    cm = pwmma.get_coupling_matrix(pair.transitions[0], CPU)
    reduced = pwmma.ChainSolver(pair, FIRST, cms=[cm])
    assert reduced._basis is not pair
    custom = cm.copy()
    custom[0, 1] = 0.15
    for physical, supplied in [(chain, None), (pair, [custom])]:
        solver = pwmma.ChainSolver(physical, FIRST, cms=supplied)
        assert solver._basis is physical
        ref = pwmma.ChainSolver(physical, CPU, cms=supplied)
        for a, b in zip(solver.sweep(FREQS), ref.sweep(FREQS)):
            np.testing.assert_array_equal(a, b[..., :1])


def test_precomputed_rectangular_overlaps_allow_roundoff_but_retain_mixing():
    port, _, feed, disk = _guides()
    chain = pwmma.Chain([port, feed, disk], sym=True)
    cms = [pwmma.get_coupling_matrix(t, CPU) for t in chain.transitions]
    cms[0][0, 0] = 1e-15  # TE10 and the first (sine) TE11 have different sectors.
    solver = pwmma.ChainSolver(chain, FIRST, cms=cms)
    assert solver._basis.wgs[1].N < feed.N
    expected = pwmma.ChainSolver(chain, CPU, cms=cms).sweep(FREQS)
    for a, b in zip(solver.sweep(FREQS), expected):
        np.testing.assert_allclose(a, b[..., :1], atol=1e-11, rtol=1e-11)
    cms[0][0, 0] = 1e-10
    assert pwmma.ChainSolver(chain, FIRST, cms=cms)._basis is chain


def test_full_and_reduced_caches_never_share_mode_prefixes(tmp_path):
    port, tall, feed, disk = _guides()
    cache = pwmma.CacheConfig(tmp_path, coupling="readwrite", surface_loss="readwrite")
    for guide, cfg in [(port, CPU), (port, FIRST), (tall, FIRST)]:
        chain = pwmma.Chain([guide, feed, disk], sym=True)
        expected = pwmma.ChainSolver(chain, cfg).sweep(FREQS)
        for _ in range(2):
            cached = pwmma.ChainSolver(chain, replace(cfg, cache=cache))
            np.testing.assert_allclose(cached.sweep(FREQS), expected, atol=1e-12, rtol=1e-12)
    # Two junctions per run. The circular pair has three distinct bases.
    assert len(list(tmp_path.rglob("geometry.json"))) == 6
    assert len(list(tmp_path.rglob("*.npy"))) == 12
    assert not pwmma.prune_cache(tmp_path, dry_run=True)["removed"]


@pytest.mark.parametrize("circle", [False, True])
def test_small_aperture_in_larger_rectangle(circle):
    outer = RecWG(a=400e-6, b=205e-6, N=43, l=30e-6)
    inner = CirWG(r=90e-6, N=24, l=40e-6) if circle else RecWG(a=181e-6, b=105e-6, N=12, l=20e-6)
    chain = pwmma.Chain([outer, inner, outer])
    full = pwmma.ChainSolver(chain, CPU).sweep(FREQS)
    first = pwmma.calc_spars_of_wgchain(chain, FREQS, FIRST, show_progress=False)
    for a, b in zip(first, full):
        np.testing.assert_allclose(a, b[..., :1], atol=1e-11, rtol=1e-11)


def test_absent_intermediate_sector_falls_back_to_full_truncation():
    port, _, _, _ = _guides()
    tiny = CirWG(r=328e-6, N=1, l=70e-6, x0=port.x0, y0=port.y0)
    chain = pwmma.Chain([port, tiny], sym=True)
    solver = pwmma.ChainSolver(chain, FIRST)
    assert solver._basis is chain
    for a, b in zip(solver.sweep(FREQS), pwmma.ChainSolver(chain, CPU).sweep(FREQS)):
        np.testing.assert_array_equal(a, b[..., :1])
