"""Independent field overlaps for displaced apertures in the waveguides mode basis."""

import numpy as np
import pytest
from waveguides import CirWG, RecWG

import pwmma
from pwmma.numerics import calc_coupling_matrix
from pwmma.utils import judge_cross_section_containment


def _field_overlap(small, large):
    # The waveguides field evaluator takes coordinates local to each guide.
    t, w = np.polynomial.legendre.leggauss(32)
    if small.cross_tag == "rec":
        x, y = np.meshgrid(t * small.a / 2, t * small.b / 2)
        weights = np.outer(w, w) * small.a * small.b / 4
    else:
        r = (1 + t) * small.r / 2
        phi = np.arange(96)[:, None] * (2 * np.pi / 96)
        x, y = r * np.cos(phi), r * np.sin(phi)
        weights = w * r * small.r / 2 * (2 * np.pi / 96)

    def fields(wg, xx, yy):
        values = [wg.get_mode_efield_distribution_at_gridpoints(i, xx, yy)
                  for i in range(wg.N)]
        return np.stack([v.Ex.real for v in values]), np.stack([v.Ey.real for v in values])

    ex, ey = fields(small, x, y)
    fx, fy = fields(large, x + (small.x0 - large.x0), y + (small.y0 - large.y0))
    return ((ex * weights).reshape(small.N, -1) @ fx.reshape(large.N, -1).T
            + (ey * weights).reshape(small.N, -1) @ fy.reshape(large.N, -1).T)


@pytest.mark.parametrize("small,large", [
    (RecWG(a=1.5, b=1, N=19), RecWG(a=3, b=2, N=25)),
    (RecWG(a=1.5, b=1, N=19), RecWG(a=np.nextafter(3.0, 4.0), b=2, N=25)),
    (RecWG(a=1.5, b=1, N=19), CirWG(r=2, N=25)),
    (CirWG(r=0.5, N=19), RecWG(a=3, b=2, N=25)),
    (CirWG(r=0.5, N=19), CirWG(r=2, N=25)),
])
def test_signed_eccentric_overlap(small, large):
    small.x0, small.y0 = 0.375, -0.25
    large.x0, large.y0 = -0.125, 0.125
    transition = pwmma.Transition(small, large)
    analytic = calc_coupling_matrix(transition)
    np.testing.assert_allclose(analytic, _field_overlap(small, large), atol=1e-10)
    cfg = pwmma.Config()
    np.testing.assert_allclose(pwmma.get_coupling_matrix(transition.swap(), cfg), analytic.T,
                               atol=1e-12)
    small.x0 += 2
    large.x0 += 2
    small.y0 -= 3
    large.y0 -= 3
    np.testing.assert_array_equal(calc_coupling_matrix(transition), analytic)


@pytest.mark.parametrize("small,large", [
    (RecWG(a=2, b=1, x0=1), RecWG(a=4, b=3)),
    (CirWG(r=1, x0=1), CirWG(r=2)),
    (CirWG(r=3e-3, x0=1.2e-3), CirWG(r=4.2e-3)),
    (CirWG(r=1, x0=1), RecWG(a=4, b=3)),
    (RecWG(a=4, b=6, x0=2), CirWG(r=5)),  # farthest corner (4, 3)
])
def test_tangent_then_partial_overlap(small, large):
    t = pwmma.Transition(small, large)
    assert judge_cross_section_containment(t) == 1
    assert judge_cross_section_containment(t.swap()) == 2
    small.x0 += 1e-6
    with pytest.raises(ValueError, match="fully contains"):
        calc_coupling_matrix(t)
    with pytest.raises(ValueError, match="fully contains"):
        pwmma.get_coupling_matrix(t, pwmma.Config())


@pytest.mark.parametrize("separation", [3, 3.1])
def test_circles_must_have_an_open_aperture(separation):
    t = pwmma.Transition(CirWG(r=1), CirWG(r=2, x0=separation))
    with pytest.raises(ValueError, match="no open common aperture"):
        pwmma.get_coupling_matrix(t, pwmma.Config())


def test_offset_cache_discriminates_direction_and_supports_slicing(tmp_path):
    cfg = pwmma.Config(cm_cache_dir=str(tmp_path), save_cm_to_cache=True, try_read_cm_from_cache=True)
    outer = CirWG(r=2, N=19)
    for x, y in [(0, 0), (0.25, 0.5), (-0.25, 0.5), (0.25, -0.5)]:
        inner = RecWG(a=1, b=0.5, x0=x, y0=y, N=13)
        t = pwmma.Transition(inner, outer)
        expected = calc_coupling_matrix(t)
        np.testing.assert_allclose(pwmma.get_coupling_matrix(t, cfg), expected, atol=1e-12)
        fewer = RecWG(a=1, b=0.5, x0=x, y0=y, N=7)
        sub = pwmma.get_coupling_matrix(pwmma.Transition(fewer, outer), cfg)
        np.testing.assert_array_equal(sub, expected[:7])
    assert len(list(tmp_path.glob("*.npy"))) == 4
    assert pwmma.prune_coupling_matrix_cache(str(tmp_path))["kept"] == 4


def test_eccentric_pillbox_against_field_integrals():
    rect = RecWG(a=7.112e-3, b=3.556e-3, l=2e-3, N=8, x0=0.12e-3, sigma=np.inf)
    guide = CirWG(r=4.2e-3, l=1.5e-3, N=15, y0=-0.15e-3, sigma=np.inf)
    disk = CirWG(r=5.4e-3, er=9.2, l=0.26e-3, N=21, x0=-0.25e-3, sigma=np.inf)
    chain = pwmma.Chain([rect, guide, disk], sym=True)
    reference_cms = [_field_overlap(rect, guide), _field_overlap(guide, disk)]
    cfg = pwmma.Config(nproc=1, use_gpu=False, use_double_precision=True)
    freqs = np.array([30e9, 33e9])

    spars = pwmma.calc_spars_of_wgchain(chain, freqs, cfg, show_progress=False)
    reference = pwmma.calc_spars_of_wgchain(chain, freqs, cfg, cms=reference_cms,
                                            show_progress=False)
    for actual, expected in zip(spars, reference):
        np.testing.assert_allclose(actual, expected, atol=1e-11)
    section = pwmma.analyze_energy_coupling(chain, freqs, cfg, sections=2,
                                            show_progress=False).sections[2]
    reference_section = pwmma.analyze_energy_coupling(
        chain, freqs, cfg, sections=2, cms=reference_cms, show_progress=False).sections[2]
    np.testing.assert_allclose(section.modal_power, reference_section.modal_power, atol=1e-11)
    np.testing.assert_allclose(section.s11_complex, reference[0][:, 0, 0], atol=1e-11)
