# Modal Energy Coupling Analysis — Physical Picture

This document describes the physical model and mathematical formulation behind
the energy coupling analysis pipeline in `pwmma`.

## 1. Mode-Matching Method (MMM)

Consider a waveguide junction connecting two waveguide sections (possibly of
different cross-section).  The transverse electric and magnetic fields on each
side are expanded as a sum of eigenmodes:

$$E_t^{(i)} = \sum_m \left(a_m^{(i)+} + a_m^{(i)-}\right) e_m^{(i)}, \qquad H_t^{(i)} = \sum_m \left(a_m^{(i)+} - a_m^{(i)-}\right) h_m^{(i)}$$

where $a_m^{+}$ and $a_m^{-}$ are the forward- and backward-propagating mode
amplitudes, and $e_m$, $h_m$ are the normalised transverse mode fields.

Continuity of the tangential fields across the junction yields a linear system
relating the mode amplitudes on the two sides.  Solving this system gives the
**generalized scattering matrix** (GSM) of the junction:

$$\begin{bmatrix} a_1^{-} \\ a_2^{+} \end{bmatrix} = \begin{bmatrix} S_{11} & S_{12} \\ S_{21} & S_{22} \end{bmatrix} \begin{bmatrix} a_1^{+} \\ a_2^{-} \end{bmatrix}$$

## 2. Coupling Matrix

The scattering formulation begins with the **coupling matrix** $C_{ij}$:

$$C_{ij} = \int_{\text{aperture}} e_i^{(1)} \cdot e_j^{(2)} \, dS$$

This overlap integral quantifies how strongly mode $i$ on side 1 couples to
mode $j$ on side 2.  For circular-to-rectangular transitions and dielectric
disks (where the aperture is the full cross-section), this matrix captures
all inter-modal coupling.

From $C_{ij}$, the GSM is constructed via a linear solve that enforces the
power-normalised continuity conditions (see `numerics/gsm.py`).
For two partially overlapping circular guides, each port is projected onto
the same tangential field basis on the lens-shaped aperture. The two
projections enter a joint solve for the aperture field.

## 3. Cascading via the Redheffer Star Product

For a chain of waveguide segments, individual GSMs are cascaded using the
Redheffer star product.  Between junctions, each waveguide segment is
represented by a diagonal propagation matrix $P$:

$$P_{mm} = e^{-\gamma_m L}$$

where $\gamma_m = \alpha_m + j\beta_m$ is the complex propagation constant
and $L$ is the segment length.  The sign convention uses $e^{+j\omega t}$,
so forward propagation multiplies by $e^{-j\beta L}$.

To cascade $S^A \star S^B$, first shift the left reference plane of $B$
through the intervening segment. Write the shifted blocks as
$\tilde B_{11}=P B_{11} P$, $\tilde B_{12}=P B_{12}$ and
$\tilde B_{21}=B_{21} P$. The block $B_{22}$ stays unchanged.

Let $u$ and $v$ be the internal waves incident on $A$ and on the shifted
$B$, respectively. For external incident waves $a_L$ and $a_R$ they obey

$$
u = \tilde B_{11}v + \tilde B_{12}a_R, \qquad
v = A_{21}a_L + A_{22}u.
$$

Eliminating $v$ gives $u=Xa_L+Ya_R$. Both responses share one coefficient
matrix, so a single factorization handles all incident modes from both ports.

$$
(I-\tilde B_{11}A_{22})
\begin{bmatrix}X & Y\end{bmatrix}
= \begin{bmatrix}\tilde B_{11}A_{21} & \tilde B_{12}\end{bmatrix}.
$$

Substituting the internal waves into the outgoing waves gives all four blocks
of the cascaded GSM, even when the two outer ports have different mode counts.

$$
\begin{aligned}
S_{11} &= A_{11}+A_{12}X, & S_{12} &= A_{12}Y, \\
S_{21} &= \tilde B_{21}(A_{21}+A_{22}X), &
S_{22} &= B_{22}+\tilde B_{21}A_{22}Y .
\end{aligned}
$$

Near a resonance, a round-trip eigenvalue can approach unity and the internal
system can amplify roundoff. Use `Config(use_double_precision=True)` when
resolving narrow resonances or checking power balance in a lossless chain.

### 3.1 Longitudinal mirror symmetry

For `Chain(..., sym=True)`, the two halves are mirror images along the
propagation axis. The centre guide appears once and has its **full physical
length** $L_c$. The transverse centres of different guides may be offset.
Equal incident waves at the external ports excite the even solution, and
opposite incident waves excite the odd solution. At the entrance to the
centre guide these give the two reflection loads

$$
L_\pm = \pm P_c, \qquad
P_c = \operatorname{diag}\bigl(e^{-\gamma_m L_c}\bigr).
$$

The wave travels half the centre length to the symmetry plane and half
back. The electric field reflects there with sign $+1$ for even excitation
and $-1$ for odd excitation. A half-chain GSM $A$ terminated by a load $L$
gives the input reflection

$$
\mathcal R(A,L) = A_{11} + A_{12}(I-LA_{22})^{-1} L A_{21}.
$$

For a central contraction or a partially overlapping aperture, the solver
uses this formula with $L_\pm$ directly. For an expansion into the centre
guide, the solver incorporates the load into the last junction equations.
Using $H$ and $Q$ from the [end-face model](junction_surface_loss.md#contained-opening),
the incident and outgoing waves on the large side satisfy $a_l=L_\pm b_l$.
Writing $b_l=2U_\pm a_s$ gives

$$
\begin{aligned}
\left[(I+L_\pm)+(H^T H+Q)(I-L_\pm)\right]U_\pm &= H^T, \\
R_\pm &= I-2H(I-L_\pm)U_\pm .
\end{aligned}
$$

Each solve has only $N_s$ right-hand sides, one per feed mode. Both signs
share $H^T H+Q$. With PEC end faces ($Q=0$) and fewer feed modes than
centre modes, the system can be reduced to order $N_s$ using

$$
D_\pm=(I-L_\pm)(I+L_\pm)^{-1}, \qquad
R_\pm=2(I+H D_\pm H^T)^{-1}-I .
$$

The solver uses the undivided equations when a diagonal denominator is
close to zero. At an exact PEC pole, a least-squares solve accommodates
undetermined centre currents that leave the feed reflection unchanged.

If a prefix precedes the final expansion, propagate the two reflections
through the feed and terminate the prefix with $P_f R_\pm P_f$.
Let $F_\pm$ be the resulting reflections at the external reference plane,
including the port delay. Superposition recovers all four blocks

$$
S_{11}=S_{22}=\tfrac12(F_++F_-), \qquad
S_{12}=S_{21}=\tfrac12(F_+-F_-).
$$

Very weak transmission can lose relative precision in the difference of
two nearly equal reflections. Use double precision or compare with the
explicit full chain when resolving deep transmission nulls.
Section-by-section field reconstruction uses the expanded physical chain.

### 3.2 Azimuthal orders at a coaxial circular expansion

Suppose the final feed and the centre section are circular and have the
same transverse centre. Each mode has an integer azimuthal order $q$.
Integration around the full aperture or metal annulus makes products of
different orders vanish. In particular,

$$
C_{ij}=0 \ \text{if}\ q^{(f)}_i\ne q^{(c)}_j,\qquad
G_{jk}=0 \ \text{if}\ q^{(c)}_j\ne q^{(c)}_k .
$$

Both angular polarizations, TE and TM modes, and all radial indices of a
given order stay together. This retains the mixed TE/TM terms. Modal
impedance and propagation are diagonal, so $H$, $Q$ and both parity
systems inherit the same separation. With $J_q$ selecting the feed modes
of order $q$ in their original ordering, the feed reflection is

$$
R_\pm = \sum_q J_q^T R_{\pm,q} J_q .
$$

Each $R_{\pm,q}$ follows from the equations in Section 3.1 using only the
matching rows and columns of $C$ and $G$. An order present only in the
centre has no incident drive. An order present only in the feed has
$H_q=0$, giving $R_{+,q}=R_{-,q}=I$ and zero transmission. The cost of
factoring the lossy centre systems scales with $\sum_q N_{c,q}^3$ over
shared orders instead of $N_c^3$.

The solver prepares the blocks once per session. It restores the full feed
ordering **before** coupling to the preceding chain, which can mix orders
through a rectangular or eccentric junction. A relative displacement of
the two circles, even a small one, or a supplied coupling matrix with
cross-order entries selects the dense equations. Small systems also use
the dense path to avoid per-order dispatch overhead.

### 3.3 Cascading consecutive coaxial steps

Every diagonal propagator and each of the four junction blocks preserve
$q$ between coaxial circular sections. Matrix products and the internal
linear solve in a Redheffer cascade therefore separate by order. The solver
can cascade an arbitrary number of steps within each order. It restores
the two dense port bases at the boundaries of each run. A rectangular or
eccentric step can then mix orders before the next run begins.

If a run ends at a mirror plane, start with the two diagonal loads from
Section 3.1. For step $i$ and order $q$, write $L$ for the reflection of
the remaining sections at its right port. The reflection at its left port
is

$$
R_{i,q}=S_{11,q}+S_{12,q}(I-L S_{22,q})^{-1}L S_{21,q}.
$$

Moving one step toward the input gives $L \gets P_{i,q}R_{i,q}P_{i,q}$.
This load is generally dense within an order. At an expansion the solver
uses the undivided equations in Section 3.1 directly with this matrix load.
At a contraction it swaps the ports of the small-to-large GSM and uses the
reflection formula above. Both parities and all orders can be batched.
Padding entries have zero coupling and propagation, and the solver discards
them when it restores the original mode ordering.

### 3.4 First-mode incidence and transverse reflections

Co-centred circles and axis-aligned rectangles share two transverse mirror
planes. Label the resulting four symmetry sectors by the two bits
$(m \bmod 2,n \bmod 2)$ of a rectangular mode. In this convention the
matching circular sectors are

| Circular potential | Sector |
|---|---|
| TE cosine or TM sine | $(q \bmod 2,0)$ |
| TE sine or TM cosine | $((q+1) \bmod 2,1)$ |

The difference between TE and TM follows from the transverse rotation in
the TE electric field. Products across distinct sectors integrate to zero
in both the aperture overlap and the end-face Gram matrix. Scalar wall
conductivities and uniform isotropic media preserve these symmetries.

For example, a rectangular TE$_{10}$ input drives the $(1,0)$ sector.
It includes all rectangular modes with odd $m$ and even $n$, plus the
odd-$q$ circular TE cosine and TM sine modes within the original truncation.
The solver checks the actual first mode at each port and takes the union
of their sectors. Since the transverse reflections and the azimuthal
separation act at different stages, first-mode selection can reduce the
basis before a run is packed by order. An offset port can prevent the global
reduction while leaving a local coaxial run intact.

## 4. Physical Meaning of the GSM Blocks

For a section excited from the left by mode $e$:

| Term | Physical Meaning |
|------|-----------------|
| $S_{11}[k,e]$ | Reflection coefficient: mode $e$ → mode $k$ on the left side |
| $S_{21}[k,e]$ | Transmission coefficient: mode $e$ → mode $k$ on the right side |

The squared magnitudes $|S_{11}[k,e]|^2$ and $|S_{21}[k,e]|^2$ represent
**power fractions** (under the normalisation used in `pwmma`, where modes
carry unit power when $|a|=1$).

## 5. Field Reconstruction

To obtain the mode amplitudes in an internal section, split the chain into left and right
sub-chains at the section of interest, each represented by a cascaded GSM.

Let the left sub-chain (from the input reference plane to the section) have
GSM blocks $L_{11}, L_{12}, L_{21}, L_{22}$, and the right sub-chain (from the
section onward) have blocks $R_{11}, R_{12}, R_{21}, R_{22}$.  Denote the
section's own one-way propagation matrix as $P = \operatorname{diag}(e^{-\gamma_m l})$.

With unit excitation in mode $e$ at the external input, the forward wave amplitude entering
the section from the left, $a_{\text{fwd\_left}}$, satisfies the linear system:

$$(I - L_{22} \tilde{R}_{11}) \, a_{\text{fwd\_left}} = L_{21}[:, e]\,p_{\text{in},e}$$

Here $p_{\text{in},e}$ propagates the incident wave to the first junction,
and $\tilde{R}_{11} = P \, R_{11} \, P$ folds the section's propagation into
the right-side reflection block.  Solving this system yields $a_{\text{fwd\_left}}$,
from which the remaining amplitudes follow directly:

$$
\begin{aligned}
a_{\text{fwd\_right}} &= P \, a_{\text{fwd\_left}} \\[2pt]
a_{\text{back\_right}} &= R_{11} \, a_{\text{fwd\_right}} \\[2pt]
a_{\text{back\_left}} &= P \, a_{\text{back\_right}}
\end{aligned}
$$

The matrix $(I - L_{22}\tilde{R}_{11})^{-1}$ captures the infinite series of
internal multiple reflections.  When $\|L_{22}\tilde{R}_{11}\| < 1$, the
Neumann expansion

$$(I - L_{22}\tilde{R}_{11})^{-1} = I + L_{22}\tilde{R}_{11} + (L_{22}\tilde{R}_{11})^2 + \cdots$$

converges, each term representing one additional round trip within the section.

At each external plane a zero-length matched through has $S_{11}=S_{22}=0$
and $S_{12}=S_{21}=I$ in the local port basis. At the input the incident
vector is the unit vector for mode $e$, and the returning wave is the
column $S_{11}[:,e]$ of the full chain. At the output the transmitted wave
is $S_{21}[:,e]$ and the incoming wave is zero. Propagating waves from the
junctions to these reference planes avoids division by the exponentially
small propagation factors of high-order evanescent modes.

## 6. Modal Power Decomposition

With the amplitudes $a_{\text{fwd\_left}}$, $a_{\text{fwd\_right}}$, $a_{\text{back\_right}}$,
and $a_{\text{back\_left}}$ reconstructed in Section 5, the net power in each mode is
computed at the left reference plane of the segment.  The expression depends on
whether the mode is propagating or evanescent.

### 6.1 Propagating Modes

For modes above cutoff ($\beta$ real, $\alpha = 0$), a lossless segment preserves
the magnitude of each travelling wave: $|a_{\text{fwd\_right}}| = |a_{\text{fwd\_left}}|$.
The net real power flowing through mode $m$ is therefore

$$P_m = |a_{\text{fwd}, m}|^2 - |a_{\text{back\_right}, m}|^2$$

which reduces to the familiar $|a^{+}|^2 - |a^{-}|^2$ evaluated at either face.

### 6.2 Evanescent Modes

For modes below cutoff ($\gamma = \alpha$, purely real), the amplitudes decay
exponentially through the segment and the left- and right-face values differ.
The power is evaluated at the **left** reference plane.  Let

$$S_m = (a_{\text{fwd\_left}, m} + a_{\text{back\_left}, m})
        (a_{\text{fwd\_left}, m} - a_{\text{back\_left}, m})^{*}.$$

The mode impedance $Z_m$ is purely imaginary below cutoff, and its sign
distinguishes TE ($\operatorname{Im}(Z_m) > 0$) from TM
($\operatorname{Im}(Z_m) < 0$) modes.  The net real power contributed by
mode $m$ is

$$P_m = \operatorname{Im}\!\big(S_m \cdot \operatorname{sgn}(\operatorname{Im}(Z_m))\big).$$

This is equivalent to the full voltage--current derivation
$P_m = -\operatorname{Re}(V I^{*})$ with
$V = \sqrt{Z_m}(a_{\text{fwd\_left}} + a_{\text{back\_left}})$,
$I = (a_{\text{fwd\_left}} - a_{\text{back\_left}})/\sqrt{Z_m}$, but the
square-root impedance factors cancel algebraically, leaving only the sign
of $\operatorname{Im}(Z_m)$.

For a single evanescent mode in a lossless structure, the real part of $P_m$
vanishes — the mode carries no net real power across the section.  The imaginary
part, however, is non-zero and represents **reactive power** stored in the
near field, which oscillates between the junction and the surrounding space.
Although an individual evanescent mode transports no real power, its amplitude
is a direct indicator of mode conversion strength: energy coupled from the
excitation mode into an evanescent mode near a discontinuity may subsequently
couple into other propagating modes downstream or contribute to resonant
energy storage near the dielectric disk.

This behaviour is mathematically isomorphic to quantum-mechanical tunneling.
The waveguide dispersion $\beta = \sqrt{k_0^2 - k_c^2}$ becomes purely imaginary
below cutoff, just as the particle wave number
$k = \sqrt{2m(E - V)}/\hbar$ becomes imaginary inside a potential barrier.
In both cases, the field (or wavefunction) decays exponentially rather than
oscillating, carrying no net real flux yet coupling the two "allowed" regions
on either side.  For the pillbox window, the evanescent modes excited at the
dielectric disk surface play the role of the barrier modes: they mediate the
interaction between propagating modes across the junction, and their decay
length (analogous to the barrier width) determines the strength of that
coupling.

## 7. Power Balance

For a lossless junction excited by a single incident mode $e$, energy
conservation requires:

$$\underbrace{\sum_{k\in\mathrm{prop}(1)} |S_{11}[k,e]|^2}_{\text{total reflection}} \; + \; \underbrace{\sum_{k\in\mathrm{prop}(2)} |S_{21}[k,e]|^2}_{\text{total transmission}} = 1$$

In the `SectionEnergyCoupling` dataclass this is computed as:

$$P_{\text{balance}} = P_{\text{reflected}} + P_{\text{propagating}} + P_{\text{evanescent}}$$

The reflected power includes all propagating input-port modes. At the input,
each outgoing evanescent mode carries zero real power on its own.

| Field | Expression |
|-------|-----------|
| `reflection_power` | $|S_{11}[e,e]|^2$ |
| `total_reflected_power` | $\sum_{k\in\mathrm{prop}(1)} |S_{11}[k,e]|^2$ |
| `total_propagating_power` | $\sum_{m \in \text{prop}} P_m$ |
| `total_evanescent_power` | $\sum_{m \in \text{evan}} P_m$ |
| `power_balance` | $P_{\text{reflected}} + P_{\text{prop}} + P_{\text{evan}} \approx 1$ |

A deviation of `power_balance` from 1 indicates numerical truncation error
(insufficient modal expansion) or a violation of the lossless assumption.

**Note on cutoff excitation:** When the excitation mode itself is below
cutoff, power balance does not hold in the conventional sense because the
incident "power" in a cutoff mode is not well-defined in the
power-normalised S-parameter formulation. For these excitations the stored
reflection total retains the all-mode squared-amplitude sum as a diagnostic.

## 8. Energy Coupling Analysis

The analysis pipeline implemented in `pwmma` goes beyond computing total
S-parameters.  For each frequency point and each mode, it computes:

1. **Forward/backward separation** — The forward and backward wave amplitudes
   $a^{+}$, $a^{-}$ are extracted from the internal GSM blocks for every
   mode at every cross-section.

2. **Per-mode net power** — $P_m$ is computed separately for propagating
   and evanescent modes using the correct physical expression for each case.

3. **Mode-by-mode accounting** — The contribution of every individual mode
   to the total reflected, transmitted, and stored power is quantified.
   This reveals *which* specific higher-order modes absorb energy from
   the excitation mode (mode conversion).

4. **Cross-section resolved** — By examining different physical sections
   along the chain, the spatial evolution of mode conversion can be traced.

## 9. Physical Interpretation of the Heatmap

In the heatmap visualisation:

- **Red (positive)** — The mode carries net power in the forward direction
  at that frequency.  Strong red in high-order modes indicates mode
  conversion.
- **Blue (negative)** — The mode carries net power in the backward
  direction.
- **White** — Zero net contribution.  The mode is either absent or fully
  decoupled.
- **Cutoff line** — Marks the boundary between propagating and evanescent
  regimes.  Its frequency dependence traces the dispersion of each mode.

Colour encodes only the direction of net power flow; whether a mode is
propagating or evanescent is read from the cutoff line, not from the
colour.

## 10. Application to Pillbox Windows

A pillbox window is a symmetric structure used to seal a vacuum envelope
while allowing RF power to pass through.  It typically consists of:

`rectangular WG → circular WG → dielectric disk → circular WG → rectangular WG`

The dielectric disk introduces strong reactive fields and can excite
higher-order modes at the disk surfaces.  The energy coupling analysis
quantifies:

- How much power is reflected into the excitation mode vs. converted to
  higher-order modes.
- How much energy is stored in evanescent modes near the disk (indicating
  resonant or near-resonant behaviour).
- Whether the modal expansion is converged (via power balance error).

