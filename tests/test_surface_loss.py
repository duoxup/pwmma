"""Independent area quadrature, boundary conditions and power checks for metal steps."""

from dataclasses import replace

import numpy as np
import pytest
from waveguides import CirWG, RecWG
from waveguides.core import impedance_matrix

import pwmma
from pwmma.gpu import is_gpu_ready
from pwmma.numerics import ApertureProjections

CPU = pwmma.Config(nproc=1, use_gpu=False, use_double_precision=True)
SIGMA = 4.5e6


def _contained():
    rect = RecWG(a=3e-3, b=2e-3, N=12, x0=0.3e-3, y0=-0.4e-3)
    circle = CirWG(r=1.4e-3, N=12, x0=0.3e-3, y0=-0.4e-3)
    outer_rect = RecWG(a=9e-3, b=6e-3, N=28)
    outer_circle = CirWG(r=4.2e-3, N=28)
    return [(rect, outer_rect), (circle, outer_circle), (rect, outer_circle), (circle, outer_rect)]


def _lens():
    return CirWG(r=4.2e-3, N=18), CirWG(r=3.9e-3, N=22, x0=1.2e-3, y0=-0.9e-3)


def _area_reference(guide, x, y, weights):
    """Subtract the independent waveguides field integral over the opening."""
    fields = [guide.get_mode_efield_distribution_at_gridpoints(i, x, y) for i in range(guide.N)]
    gram = np.eye(guide.N)
    for component in ("Ex", "Ey"):
        values = np.stack([getattr(field, component).real for field in fields])
        gram -= (values * weights).reshape(guide.N, -1) @ values.reshape(guide.N, -1).T
    return gram


@pytest.mark.parametrize(
    "small,large",
    _contained()
    + [
        # Nearly degenerate cutoff frequencies need a stable limit of Green's formula.
        (CirWG(r=1.4e-3, x0=0.4e-3, N=12), RecWG(a=9e-3 * (1 + 1e-9), b=6e-3, N=28)),
    ],
)
def test_contained_gram_against_area_integral(small, large):
    t, w = np.polynomial.legendre.leggauss(28)
    if small.cross_tag == "rec":
        x, y = np.meshgrid(t * small.a / 2, t * small.b / 2)
        weights = np.outer(w, w) * small.a * small.b / 4
    else:
        phi = np.arange(72)[:, None] * (2 * np.pi / 72)
        r = (t + 1) * small.r / 2
        x, y = r * np.cos(phi), r * np.sin(phi)
        weights = r * w * small.r / 2 * (2 * np.pi / 72)
    expected = _area_reference(large, x + small.x0, y + small.y0, weights)
    transition = pwmma.Transition(small, large)
    left, right = pwmma.get_surface_loss_matrices(transition, CPU)
    assert left is None
    np.testing.assert_allclose(right, expected, atol=2e-12, rtol=0)
    np.testing.assert_array_equal(right, right.T)
    np.testing.assert_array_equal(
        pwmma.get_surface_loss_matrices(transition.swap(), CPU).left, right
    )


def test_lens_grams_against_area_integrals():
    # Slice the lens normal to the centre line, splitting at the common chord.
    left, right = _lens()
    d = np.hypot(right.x0, right.y0)
    chord = (d**2 + left.r**2 - right.r**2) / (2 * d)
    t, w = np.polynomial.legendre.leggauss(28)
    parts = []
    for center, r, sign in [(0, left.r, 1), (d, right.r, -1)]:
        angle = np.arccos(sign * (chord - center) / r)
        theta = (t[:, None] + 1) * angle / 2
        height = r * np.sin(theta)
        x = center + sign * r * np.cos(theta)
        y = height * t
        parts.append(
            (
                (x * right.x0 - y * right.y0) / d,
                (x * right.y0 + y * right.x0) / d,
                height**2 * np.outer(w, w) * angle / 2,
            )
        )
    x, y, weights = np.hstack(parts)
    faces = pwmma.get_surface_loss_matrices(pwmma.Transition(left, right), CPU)
    for guide, gram in zip((left, right), faces):
        ref = _area_reference(guide, x - guide.x0, y - guide.y0, weights)
        np.testing.assert_allclose(gram, ref, atol=2e-12, rtol=0)
        assert np.linalg.eigvalsh(gram).min() >= -2e-12


@pytest.mark.parametrize("left,right", _contained() + [_lens()])
def test_impedance_boundary_power_and_reversal(left, right):
    f = 67e9
    left.l = right.l = 0.0
    left.sigma = right.sigma = np.inf
    cfg = replace(CPU, junction_sigma=SIGMA)
    chain = pwmma.Chain([left, right])
    (transition,) = chain.transitions
    cm = pwmma.get_coupling_matrix(transition, cfg)
    solver = pwmma.ChainSolver(chain, cfg, cms=[cm])
    s = solver.smatrix_at(f)
    reverse = pwmma.ChainSolver(pwmma.Chain([right, left]), cfg).smatrix_at(f)
    for forward, backward in zip(s, reversed(reverse)):
        np.testing.assert_allclose(forward, backward, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(s[1], s[2].T, atol=1e-11)

    # At the reference planes I points into the junction on both sides.
    rs = np.sqrt(np.pi * f * (4e-7 * np.pi) / SIGMA)
    faces = pwmma.get_surface_loss_matrices(transition, cfg)
    current, aperture_voltage = [], []
    emitted = dissipated = 0.0
    for idx, (guide, gram) in enumerate(zip(chain.wgs, faces)):
        z = impedance_matrix(guide, np.array([f]))[0].conj()
        a = np.zeros(guide.N)
        a[0] = 1 - idx
        b = s[2 * idx][:, 0]
        i = (a - b) / np.sqrt(z)
        v = (a + b) * np.sqrt(z)
        current.append(i)
        emitted += np.sum(np.abs(b[z.real > 0]) ** 2)
        if gram is not None:
            dissipated += rs * np.vdot(i, gram @ i).real
            v -= (1 + 1j) * rs * (gram @ i)
        aperture_voltage.append(v)

    assert dissipated > 0
    assert 1 - emitted == pytest.approx(dissipated, abs=1e-12)
    if isinstance(cm, ApertureProjections):
        p = np.vstack(cm)
        v = np.concatenate(aperture_voltage)
        np.testing.assert_allclose(p.T @ np.concatenate(current), 0, atol=1e-12)
        np.testing.assert_allclose(p @ np.linalg.lstsq(p, v, rcond=None)[0], v, atol=1e-11)
    else:
        np.testing.assert_allclose(current[0], -cm @ current[1], atol=1e-12)
        np.testing.assert_allclose(aperture_voltage[1], cm.T @ aperture_voltage[0], atol=1e-11)


def _window():
    return [
        RecWG(a=0.381e-3, b=0.1905e-3, l=0.5e-3, N=12, sigma=SIGMA),
        CirWG(r=0.328e-3, l=0.1189e-3, N=32, sigma=SIGMA),
        CirWG(r=0.766e-3, l=0.0838e-3, er=5.68, N=80, sigma=SIGMA),
    ]


def test_symmetric_chain_selective_loss_and_sweep():
    a, b, c = _window()
    cfg = replace(CPU, junction_sigma=(None, SIGMA))
    sym = pwmma.ChainSolver(pwmma.Chain([a, b, c], sym=True), cfg)
    full = pwmma.ChainSolver(
        pwmma.Chain([a, b, c, b, a]), replace(CPU, junction_sigma=[np.inf, SIGMA, SIGMA, np.inf])
    )
    freqs = [615.54e9, 703.74e9]
    sweep = sym.sweep(np.array(freqs))
    for idx, f in enumerate(freqs):
        np.testing.assert_allclose([v[idx] for v in sweep], sym.smatrix_at(f), atol=1e-12)
        np.testing.assert_allclose(sym.smatrix_at(f), full.smatrix_at(f), atol=1e-12)
    pec = pwmma.ChainSolver(sym.chain, CPU).smatrix_at(freqs[0])
    assert abs(pec[0][0, 0] - sweep[0][0, 0, 0]) > 1e-6


@pytest.mark.parametrize("sigma", [0, -1, np.nan, -np.inf, True, 1j, "2", [1.0], [None, 0]])
def test_reject_invalid_sigma(sigma):
    with pytest.raises(ValueError, match="junction_sigma"):
        pwmma.ChainSolver(pwmma.Chain(_window()), replace(CPU, junction_sigma=sigma))


def test_skip_pec_and_uniform_faces(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected surface integral")

    monkeypatch.setattr(pwmma.surface_loss, "surface_gram", unexpected)
    a, b, _ = _window()
    for guides, sigma in [([a, b], np.inf), ([a, a], SIGMA)]:
        chain = pwmma.Chain(guides)
        actual = pwmma.ChainSolver(chain, replace(CPU, junction_sigma=sigma)).smatrix_at(650e9)
        expected = pwmma.ChainSolver(chain, CPU).smatrix_at(650e9)
        for x, y in zip(actual, expected):
            np.testing.assert_array_equal(x, y)


def test_cached_gram_reuse(tmp_path, monkeypatch):
    cfg = replace(CPU, cache=pwmma.CacheConfig(tmp_path, surface_loss="readwrite"))
    _, b, c = _window()
    gram = pwmma.get_surface_loss_matrices(pwmma.Transition(b, c), cfg).right
    assert len(list(tmp_path.rglob("*.npy"))) == 1
    monkeypatch.setattr(
        pwmma.surface_loss, "surface_gram", lambda *a, **k: pytest.fail("Expected cache hit")
    )
    smaller = CirWG(r=c.r, N=30)
    cached = pwmma.get_surface_loss_matrices(pwmma.Transition(smaller, b), cfg).left
    np.testing.assert_array_equal(cached, gram[:30, :30])


@pytest.mark.parametrize("double", [True, False])
def test_gpu_gram_and_sweep(double, tmp_path):
    if not is_gpu_ready():
        pytest.skip("CuPy device unavailable")
    cpu = replace(CPU, junction_sigma=SIGMA, use_double_precision=double)
    gpu = replace(cpu, use_gpu=True, cache=pwmma.CacheConfig(tmp_path, surface_loss="readwrite"))
    for chain in [
        pwmma.Chain(_window(), sym=True),
        pwmma.Chain(_lens()),
        pwmma.Chain(_contained()[-1]),
    ]:
        for transition in chain.transitions:
            ref = pwmma.get_surface_loss_matrices(transition, cpu)
            actual = pwmma.get_surface_loss_matrices(transition, gpu)
            for a, b in zip(actual, ref):
                if b is not None:
                    np.testing.assert_allclose(a.get(), b, atol=2e-11, rtol=0)
        f = 650e9 if chain.sym else 67e9
        expected = pwmma.ChainSolver(chain, cpu).smatrix_at(f)
        result = pwmma.ChainSolver(chain, gpu).smatrix_at(f)
        tol = 2e-10 if double else 3e-5
        for a, b in zip(result, expected):
            assert a.dtype == b.dtype == (np.complex128 if double else np.complex64)
            np.testing.assert_allclose(a, b, atol=tol, rtol=tol)
