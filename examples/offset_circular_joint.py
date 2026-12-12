"""Numerical experiment for a flush joint between two equal circular bores.

Run with: python examples/offset_circular_joint.py

Lengths are in metres. The parallel bores meet on a PEC plane without a gap.
The output blocks use pwmma's wave convention and reference planes at the joint.
This example investigates low-order excitations at small lateral offsets. Vary
both port and aperture truncations, and refine quadrature to check convergence.

The aperture-field approach is related to Yahia, Tao & Sakli, PIER Letters 51
(2015), https://www.jpier.org/ac_api/preview.php?id=14120902&t=ab . Here the
trial fields are mapped circular modes on the exact lens rather than mesh edges.
"""

import numpy as np
from waveguides import CirWG

from pwmma.numerics import ApertureProjections, calc_scattering_matrix, lens_projections


def joint_s(projections, zleft, zright):
    """Joint blocks without propagation through either feed section."""
    return calc_scattering_matrix(
        ApertureProjections(*projections), zleft, zright, cnp=np, dtype=np.complex128
    )


if __name__ == "__main__":
    radius, freq = 4.2e-3, 26e9
    left = CirWG(r=radius, N=128, sigma=np.inf)
    right = CirWG(r=radius, N=128, sigma=np.inf)
    z = left.impedance_at(freq)
    for dx in [0.0, 0.10e-3]:
        right.x0 = dx
        p = lens_projections(left, right, 80)
        print(f"Displacement {dx*1e3:g} mm. Input modes: {left.mode_name_list[:2]}")
        for n, m in [(32, 16), (64, 32), (96, 48), (128, 64), (128, 80)]:
            s11, _, s21, _ = joint_s([b[:n, :m] for b in p], z[:n], z[:n])
            # At 26 GHz only the two TE11 polarizations propagate in these ports.
            balance = (np.abs(s11[:2, :2])**2 + np.abs(s21[:2, :2])**2).sum(axis=0)
            print(n, m, 'abs(S11) TE11 polarizations', np.abs(s11.diagonal()[:2]),
                  'max power residual', np.max(abs(balance-1)))
