# Metal loss at waveguide junctions

A waveguide step exposes a metal face normal to the axis. Strong tangential
magnetic fields can drive large currents there, particularly at a resonance
of a wide dielectric disk. The real part of the surface impedance dissipates
power. The imaginary part changes the phase of the reflection and can shift
the resonance.

The solver imposes the impedance boundary condition when assembling the
junction scattering matrix. The modal impedances of the uniform guides,
their propagation factors, the aperture coupling matrices and the cascade
algorithm all retain their original definitions.

## Running a comparison

The following symmetric window has two rectangular-to-circular shoulders
and two annular disk faces. The mode counts are illustrative. Increase them
and refine the frequency grid when resolving narrow features.

```python
import numpy as np
import pwmma
from waveguides import CirWG, RecWG

sigma = 4.5e6  # S/m
port = RecWG(a=.381e-3, b=.1905e-3, l=.5e-3, N=50, sigma=sigma)
feed = CirWG(r=.328e-3, l=.1189e-3, N=200, sigma=sigma)
disk = CirWG(r=.766e-3, l=.0838e-3, er=5.68, N=1100, sigma=sigma)
chain = pwmma.Chain([port, feed, disk], sym=True)
cache = pwmma.CacheConfig(coupling="readwrite", surface_loss="readwrite")

for faces in (None, (None, sigma), sigma):
    cfg = pwmma.Config(junction_sigma=faces, cache=cache, use_double_precision=True)
    solver = pwmma.ChainSolver(chain, cfg)
    s11, _, s21, _ = solver.smatrix_at(703.74e9)
    print(faces, 20 * np.log10(abs(s11[0, 0])), 20 * np.log10(abs(s21[0, 0])))
```

| `junction_sigma` | Shoulders | Disk faces |
|---|---|---|
| `None` or `np.inf` | PEC | PEC |
| `(None, sigma)` | PEC | Finite conductivity |
| `(sigma, None)` | Finite conductivity | PEC |
| `sigma` | Finite conductivity | Finite conductivity |

The sidewall conductivity stays fixed throughout this example. A sequence
must match `chain.transitions` before mirroring. An explicit five-section
chain takes four entries. A partial overlap uses one conductivity for both
metal faces of that joint. A flush interface between identical cross sections
has no exposed face, even if the dielectric changes.

## Which fields enter the loss?

Use RMS phasors with time dependence $e^{+j\omega t}$. For a smooth,
nonmagnetic good conductor much thicker than the skin depth, the local
surface impedance in ohms is

$$
Z_w=(1+j)R_s,\qquad R_s=\sqrt{\pi f\mu_0/\sigma}.
$$

Let $\Omega_p$ be the cross section of port $p$, $A=\Omega_1\cap\Omega_2$ the aperture,
and $M_p=\Omega_p\setminus A$ the metal visible from that port. Use the **same**
real, normalized transverse electric basis $\mathbf e_i$ as the aperture
coupling calculation. The dimensionless Gram matrix on port $p$ is

$$
G^{(p)}_{ij} =
\int_{M_p}\mathbf e_i\cdot\mathbf e_j\,dA
= \delta_{ij}-\int_A\mathbf e_i\cdot\mathbf e_j\,dA .
$$

Both indices refer to modes of port $p$. In contrast, $C_{ij}$ for a
contained step pairs modes of two different guides. Truncating either
modal basis generally makes $I-C^T C$ an inaccurate substitute for the
metal integral. Direct evaluation of $G$ avoids this extra approximation.

With modal current $\mathbf i_p$ directed **into** the junction, the
dissipated power is $R_s\mathbf i_p^\dagger G^{(p)}\mathbf i_p$. A passive
face has a symmetric $G$ with eigenvalues in $[0,1]$ up to numerical
roundoff. Evanescent modes contribute to the local current and must be
retained when evaluating the loss.

## Green identities on the aperture boundary

[The integral kernel](../src/pwmma/numerics/green.py) evaluates traces on
$\partial A$. The supported boundaries are the four edges of a rectangle,
a complete circle, and the two arcs of intersecting circles. Straight edges
and individual arcs use Gauss–Legendre quadrature. A complete circle uses a
periodic midpoint rule. The sample count grows with the largest transverse
wavenumber on the metal-bearing side. The aperture can be displaced in both
transverse directions.

Write $\mathbf e_{\rm TE}=\hat{\mathbf z}\times\nabla H$ and
$\mathbf e_{\rm TM}=-\nabla F$, including each mode's normalization and
sign in the scalar potential. For two modes of the same family, use
$\nabla^2 f_i=-\lambda_i f_i$ with $\lambda_i=k_{c,i}^2$. Put
$\mathbf t=(-n_y,n_x)$ for the outward unit normal $\mathbf n$, and write
$n_i=\partial_n f_i$, $t_i=\partial_t f_i$. Define

$$
B_{ij}=\oint_{\partial A} f_i n_j\,ds,\qquad
M_{ij}=\int_A\nabla f_i\cdot\nabla f_j\,dA.
$$

Green's first identity gives $B_{ij}=M_{ij}-\lambda_j\int_A f_i f_j\,dA$.
Interchanging $i,j$ and eliminating the scalar volume integral gives

$$
M_{ij}=\frac{\lambda_i B_{ij}-\lambda_j B_{ji}}{\lambda_i-\lambda_j}.
$$

The diagonal and degenerate modes require a different expression.
Let $\mathbf r$ be the position relative to the port center,
$r_n=\mathbf r\cdot\mathbf n$, $r_t=\mathbf r\cdot\mathbf t$,
$s=(\lambda_i+\lambda_j)/2$ and $\Delta=\lambda_i-\lambda_j$.
For $|k_{c,i}-k_{c,j}|\max_{\partial A}|\mathbf r|<10^{-6}$ the code uses

$$
\begin{aligned}
2M_{ij}\simeq B_{ij}+B_{ji}
+\oint_{\partial A}\Big[&
r_n(n_i n_j-t_i t_j+s f_i f_j)
+r_t(t_i n_j+t_j n_i)\\
&+\tfrac{\Delta}{4}|\mathbf r|^2(f_i n_j-f_j n_i)\Big]ds .
\end{aligned}
$$

This dilation identity is exact at $\Delta=0$. For a nearly degenerate
pair the term omitted from the right side is
$-\Delta^2\int_A|\mathbf r|^2 f_i f_j\,dA/4$. The correction linear in
$\Delta$ avoids subtracting nearly equal boundary integrals. See also
[Alex Barnett, Appendix H on boundary reduction of Helmholtz integrals](https://www-heller.harvard.edu/sites/g/files/omnuum7821/files/hellergroup/files/alex_barnett_thesis.pdf#page=188).

For a TE/TM pair the aperture overlap is
$-\oint_{\partial A} H_i\,\partial_t F_j\,ds$ by Green's theorem.
Subtracting it from the full-section inner product gives a **positive**
boundary integral in the mixed block of $G$. The reverse block is its
transpose. These identities do not require azimuthal or mirror symmetry.

## From the impedance boundary to the scattering matrix

Let $a_p,b_p$ denote incident and outgoing waves, $Z_p$ the diagonal modal
impedance and $D_p=\sqrt{Z_p}$ in the following equations. Modal voltage
and inward current obey $v_p=D_p(a_p+b_p)$ and $i_p=D_p^{-1}(a_p-b_p)$.
The equations use the external phasor convention. Internally,
[the junction solver](../src/pwmma/numerics/gsm.py) uses conjugated
impedances and conjugates the resulting scattering blocks before cascading.
It therefore inserts $Z_w^*$ in the internal system. Products in that system
use ordinary transpose. The conjugate transpose enters the power calculation.

### Contained opening

Order the ports as small $s$ and large $l$, with $C$ of size $N_s\times N_l$.
Only the large side has exposed metal. Projecting the tangential boundary
conditions gives

$$
i_s=-C i_l,\qquad v_l=C^T v_s+Z_w G_l i_l.
$$

Set $H=D_s C D_l^{-1}$, $Q=Z_w D_l^{-1}G_lD_l^{-1}$ and
$X=(I+H^T H+Q)^{-1}$. The generalized scattering matrix is

$$
S=\begin{pmatrix}
I-2H X H^T & 2H X\\
2X H^T & I-2X
\end{pmatrix}.
$$

The implementation solves a dense linear system for $X$. Reversing a step
swaps the port labels. At a PEC step the solver keeps the existing, cheaper
small-port elimination. A lossy step generally requires a solve of order
$N_l$ at each frequency, which can dominate the cost for a large disk.
For a [mirror-symmetric window](physical_picture.md#31-longitudinal-mirror-symmetry),
the solver can incorporate the even and odd loads directly at the disk
entrance. Each system then needs only $N_s$ right-hand sides.

### Partial overlap of two circles

Both sides can carry current on metal. Let $P_p$ map a shared aperture
field $e$ into the basis on port $p$. Stack $W_p=D_p^{-1}P_p$ vertically
to form $W$, and put $Q_p=Z_wD_p^{-1}G_p D_p^{-1}$,
$Q=\operatorname{diag}(Q_1,Q_2)$ and $X=(I+Q)^{-1}$.
The two boundary conditions are

$$
(I+Q)(a-b)+We=2a,\qquad W^T(a-b)=0 .
$$

Eliminating $e$ gives

$$
S=I-2X+2X W(W^T XW)^{-1}W^T X .
$$

The solver handles the two blocks of $X$ separately. Setting $Q=0$ recovers
the usual common-aperture expression.

## Reuse and validation

- `pwmma.get_surface_loss_matrices(transition, cfg)` returns `left` and `right`
  in chain order. Each exposed side has a real float64 array on the chosen
  NumPy or CuPy backend. Other sides are `None`. This explicit geometry query
  works even with PEC settings.
- `ChainSolver` prepares the matrices once for lossy steps. Changing frequency
  changes $Z_w$ and the modal factors. A new solver can reuse the cached
  geometry when changing conductivity or permittivity. The solve uses the
  configured precision. Disk caching is optional and independent of $C$.
- [Tests](../tests/test_surface_loss.py) compare $G$ with two-dimensional
  modal field integrals. They also check the complex boundary residual,
  reciprocity under port reversal and the balance of incident, outgoing
  and dissipated power in the absence of propagation loss.
- Check mode-count and frequency convergence independently. Close to a
  high-Q resonance, use double precision and refine the sweep near the peak.
  The approximation assumes local surface impedance and ideal sharp edges.
  Gaps, contact resistance, roughness and finite-thickness coatings require
  additional physical input.
- `analyze_energy_coupling` always uses a lossless reference structure.
  Its modal powers cannot measure the dissipated power of this model.
