"""Check the shared internal solve against the four Redheffer formulas."""

from unittest.mock import patch

import numpy as np
import pytest

from pwmma import gpu
from pwmma.numerics.gsm import cascade_generalized_scattering_matrice as cascade


def _four_solve_reference(SA, SB, p):
    a11, a12, a21, a22 = SA
    b11, b12, b21, b22 = SB
    if p is not None:
        P = np.diag(p) if p.ndim == 1 else p
        b11, b12, b21 = P @ b11 @ P, P @ b12, b21 @ P

    eye = np.eye(a22.shape[0], dtype=a22.dtype)
    left = eye - b11 @ a22
    right = eye - a22 @ b11
    return (
        a11 + a12 @ np.linalg.solve(left, b11 @ a21),
        a12 @ np.linalg.solve(left, b12),
        b21 @ np.linalg.solve(right, a21),
        b22 + b21 @ np.linalg.solve(right, a22 @ b12),
    )


@pytest.mark.parametrize("use_gpu", [False, True], ids=["cpu", "gpu"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("propagation", ["direct", "diagonal", "dense"])
def test_one_solve_for_both_ports(use_gpu, dtype, propagation):
    if use_gpu and not gpu.is_gpu_ready():
        pytest.skip("CuPy device unavailable")
    xp = gpu.get_array_backend(use_gpu)
    rng = np.random.default_rng(429)

    def block(*shape):
        return (0.15 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))).astype(dtype)

    # Independent blocks with unequal port sizes rule out symmetry assumptions.
    lft, n, rgt = 3, 7, 5
    SA = block(lft, lft), block(lft, n), block(n, lft), block(n, n)
    SB = block(n, n), block(n, rgt), block(rgt, n), block(rgt, rgt)
    p = {"direct": None, "diagonal": block(n), "dense": block(n, n)}[propagation]
    expected = _four_solve_reference(SA, SB, p)

    with patch.object(xp.linalg, "solve", wraps=xp.linalg.solve) as solve:
        actual = cascade(SA, SB, p_int=p, cnp=xp)
    solve.assert_called_once()
    matrix, rhs = solve.call_args.args
    assert matrix.shape == (n, n)
    assert rhs.shape == (n, lft + rgt)

    tol = 1e-6 if dtype == np.complex64 else 1e-13
    for result, reference in zip(actual, expected, strict=True):
        assert isinstance(result, xp.ndarray) and result.dtype == dtype
        np.testing.assert_allclose(result.get() if use_gpu else result, reference,
                                   rtol=tol, atol=tol)


def test_near_resonance_transmits_through_two_lossless_reflectors():
    # One round-trip eigenvalue is very close to unity. Both channels have
    # perfect transmission when the two reflectors face each other in phase.
    r = np.array([1 - 1e-10, 0.5])
    reflection = np.diag(r)
    transmission = np.diag(np.sqrt(1 - r**2))
    SA = -reflection, transmission, transmission, reflection
    s11, s12, s21, s22 = cascade(SA, reversed(SA))
    for block in (s11, s22):
        np.testing.assert_allclose(block, 0, atol=1e-13)
    for block in (s12, s21):
        np.testing.assert_allclose(block, np.eye(2), rtol=1e-13, atol=1e-13)
