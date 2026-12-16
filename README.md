# pwmma

**Pillbox Window Mode-Matching Algorithm**

A Python library for computing scattering parameters (S-parameters) of waveguide junctions using the mode-matching method. Supports rectangular and circular waveguide geometries with optional GPU acceleration.

## Requirements

### Standard dependencies (PyPI)

- Python >= 3.10
- numpy, scipy, tqdm

### Private dependencies (not on PyPI)

The following packages must be installed manually before installing `pwmma`:

| Package | Purpose |
|---------|---------|
| `waveguides` | Rectangular / circular waveguide mode definitions |

### Optional: GPU acceleration

```bash
pip install cupy-cuda12x   # adjust cuda version to match your system
```

## Installation

```bash
pip install -e .
# or with dev tools
pip install -e ".[dev]"
```

## GUI

Install the GUI extra and launch the browser app:

```bash
pip install -e ".[gui]"
pwmma-gui
```

This opens an interactive analyzer to assemble a waveguide chain, configure the
computation, run it, and explore the S-parameter and energy-coupling results
(with a live structure preview). On WSL the local server is reachable from the
Windows browser at the printed `http://localhost:<port>` address.

## Quick start

```python
import numpy as np
from waveguides import RecWG, CirWG
import pwmma

# Define waveguides
rwg = RecWG(a=7.112e-3, b=3.556e-3, l=2e-3,    N=100)
cwg = CirWG(r=4.2e-3,               l=1.5e-3,  N=400)
dsk = CirWG(r=5.4e-3, er=9.2,       l=0.26e-3, N=800)

# Build a symmetric chain: rwg -- cwg -- dsk -- cwg -- rwg
chain = pwmma.Chain([rwg, cwg, dsk], sym=True)

# Configure computation
config = pwmma.Config(nproc=8, use_gpu=True, use_double_precision=False)

# Frequency sweep
freqs = np.linspace(26e9, 40e9, 141)

# Compute S-parameters
s11, s12, s21, s22 = pwmma.calc_spars_of_wgchain(chain, freqs, config)
# Each is a (n_freqs, N1, N1) array of complex mode coupling coefficients.
# s11[i] = S11 matrix at freqs[i], etc.

# Analyze modal net-power contributions in the dielectric section
analysis = pwmma.analyze_energy_coupling(chain, freqs, config, sections=2)
section = analysis.sections[2]
# section.modal_power.shape == (n_freqs, chain.wgs[2].N) for non-symmetric chains.
# For symmetric chains, section indices refer to the expanded physical chain.
fig, axes = pwmma.plot_section_energy_coupling(section)
analysis.save_npz("energy_coupling.npz")
```

With `sym=True`, the S-parameter solver uses
[even and odd excitations](docs/physical_picture.md#31-longitudinal-mirror-symmetry)
to compute all four blocks. Enter the full length of the centre section.
Transverse offsets are allowed when the two halves mirror each other.
For unequal port lengths or different junctions on the two sides, supply
the full sequence with `sym=False`. Internal field analysis always uses the
expanded physical chain.

## Port excitation and symmetry

Use **Solver settings → Port excitation** in the GUI or set
`Config.excitation_mode` in Python. The default `"all"` returns every
incident column. Integer `0` excites the first mode at each external port.

```python
config = pwmma.Config(excitation_mode=0, use_gpu=True, junction_sigma=4.5e6)
solver = pwmma.ChainSolver(chain, config)
s11, s12, s21, s22 = solver.sweep(freqs)
reflection = s11[:, 0, 0]
transmission = s21[:, 0, 0]
```

With `0`, each block has shape `(n_freqs, N_response, 1)` or
`(N_response, 1)` for `smatrix_at`. Response indices keep their original
numbering. S11 and S12 use port 1 rows, S21 and S22 use port 2 rows.
The GUI allows all response modes in a uniform sweep. Adaptive plots show
the first-mode pair. Energy analysis retains its independent excitation
argument and the full physical mode list.

On a centered chain the solver keeps the transverse reflection sectors of
both incident modes, including their higher-order and evanescent modes.
Keep the original truncations `N`. A relative offset, an empty sector in
an intermediate guide, or supplied coupling matrices that mix retained and
excluded modes beyond FP64 roundoff cause a full-basis solve with the same
single-column output. Supply `cms=` in the original mode numbering.

With either setting, the CPU and GPU solvers automatically separate
[azimuthal orders](docs/physical_picture.md#32-azimuthal-orders-at-a-coaxial-circular-expansion)
in sufficiently large runs of coaxial circular guides. A chain can contain
several runs of any length, including contractions, equal radii and
dielectric changes. Each rectangular or eccentric junction ends a run.
This optimization works for both `sym=True` and `sym=False`.

## Off-center waveguide sections

Set each center in the same transverse coordinate system, in metres (millimetres
in the GUI). For example, this symmetric window has an offset rectangular port
and an independently displaced dielectric disk.

```python
port = RecWG(a=7.112e-3, b=3.556e-3, l=2e-3, N=100, x0=0.12e-3, y0=-0.08e-3)
guide = CirWG(r=4.2e-3, l=1.5e-3, N=400)
disk = CirWG(r=5.4e-3, l=0.26e-3, er=9.2, N=800, y0=0.25e-3)
chain = pwmma.Chain([port, guide, disk], sym=True)
```

Two circular guides may also meet at a partially overlapping aperture. Their
axes must be parallel and the center distance must be less than the sum of
the radii. The joint is flush, with metal outside the common opening.
Junctions involving an axis-aligned rectangle require one section to contain
the other, allowing internal tangency.

```python
left = CirWG(r=4.2e-3, l=5e-3, N=513, sigma=np.inf)
right = CirWG(r=4.2e-3, l=5e-3, N=513, sigma=np.inf, y0=1e-3)
joint = pwmma.Chain([left, right])
cfg = pwmma.Config(use_gpu=False, use_double_precision=True)
cms = [pwmma.get_coupling_matrix(t, cfg) for t in joint.transitions]
s11, s12, s21, s22 = pwmma.ChainSolver(joint, cfg, cms=cms).smatrix_at(26e9)
energy = pwmma.analyze_energy_coupling(joint, [26e9], cfg, cms=cms)
```

For partial circular overlap, `get_coupling_matrix` returns
`ApertureProjections(left, right)` in chain order. The solver reuses these
projections across frequencies. Disk cache hits require the same mode counts
on both ports. Include evanescent modes and check convergence with increasing
`N`, especially for weak reflections from small displacements.

[Coupling formulas and references](docs/eccentric_junctions.md)

## Coupling matrices on the GPU

`Config(use_gpu=True)` and the GUI's **GPU** checkbox select CuPy for
coupling construction, end-face integrals and the scattering solve. When
the GPU is unavailable the solver logs a warning and uses NumPy. Set
`use_gpu=False` to run on the CPU without probing CUDA.

`get_coupling_matrix` returns real float64 matrices **on the selected
device**, including cache hits. For two partially overlapping circles both
members of `ApertureProjections` follow this rule. Pass them directly to
the solver. The solver converts to the requested complex precision once
and returns NumPy S-parameters. For a standalone CuPy matrix use `cm.get()`
to inspect it on the CPU.

```python
cfg = pwmma.Config(use_gpu=True, use_double_precision=True)
cms = [pwmma.get_coupling_matrix(t, cfg) for t in chain.transitions]
solver = pwmma.ChainSolver(chain, cfg, cms=cms)
s11, s12, s21, s22 = solver.smatrix_at(32e9)
```

Mode lists, geometry and quadrature nodes are prepared on the CPU. CuPy
evaluates field samples, special functions, mode overlaps and matrix
products. The kernels tile the work to bound temporary storage. Fresh
matrices stay on the device through the solve. Saving a disk cache entry
also copies its real coefficients to the host.

Run [the benchmark](examples/benchmark_coupling.py) with
`python examples/benchmark_coupling.py` to compare uncached construction
on your machine. It synchronizes CUDA, reports the first GPU call per case
and compares the median of five warm GPU calls with three warm CPU calls.
The pool column measures additional memory reserved by CuPy during the
first call. It excludes the CUDA context and solver allocations. Small
junctions can take longer on the GPU due to kernel launch overhead.
Coupling construction runs once per solver, so its speedup applies to
setup and repeated geometry changes.

## Junction end-face loss

Each guide's `sigma` controls its longitudinal sidewall loss. Use
`Config.junction_sigma` (S/m) for the metal exposed at the junctions.
The default `None` and positive infinity give PEC end faces. For the symmetric
three-section chain in the quick start, the solver mirrors both settings.

```python
all_faces = pwmma.Config(junction_sigma=4.5e6, use_double_precision=True)
rings_only = pwmma.Config(junction_sigma=(None, 4.5e6), use_double_precision=True)
solver = pwmma.ChainSolver(chain, rings_only)
s11, s12, s21, s22 = solver.smatrix_at(32e9)
```

A sequence has one entry per transition **as supplied**. In the GUI, **σ**
sets the sidewall conductivity for each waveguide and **Junction σ** sets
the end-face conductivity for every step. Leave either field blank or type
`PEC` for a perfect conductor. For an all-PEC model, clear every **σ** cell
and **Junction σ**. In Python, set `sigma=np.inf` on each guide and use
`junction_sigma=None`. A finite value such as `9e9` still gives conductor
loss. Dielectric loss is controlled separately by the permittivity.

Uniform and adaptive S-parameter sweeps include the loss. Modal energy
analysis always uses lossless materials and PEC boundaries.

[End-face boundary condition, Green integrals and validation](docs/junction_surface_loss.md)

## Energy coupling analysis

`analyze_energy_coupling(...)` recovers the modal net-power contribution on one or more physical
waveguide sections of a chain. It is intended for inspecting which propagating and evanescent
modes participate in energy transfer inside a multi-section window structure.

### Section indexing

The `sections` argument always uses the expanded physical chain index.

For example:

```python
chain = pwmma.Chain([rwg, cwg, dsk], sym=True)
```

is analyzed as the physical chain:

```python
[rwg, cwg, dsk, cwg, rwg]
```

With `sections=None` the analysis covers all five sections, including the
matched input and output planes. The GUI uses the same indices.

- `0`: input rectangular guide
- `1`: left circular guide
- `2`: dielectric window
- `3`: right circular guide
- `4`: output rectangular guide

For a two-guide chain, indices `0` and `1` are the input and output guides.
At the input, reflected power in other propagating modes contributes negative
net power. Use the heatmap or a linear scale to see its sign.

### Result objects

The analysis API returns a `ChainEnergyCouplingResult`, whose `.sections` dict contains one
`SectionEnergyCoupling` per requested section.

Each `SectionEnergyCoupling` stores:

- `freqs`: frequency array
- `mode_ids`: modal indices in that waveguide section
- `modal_power`: per-mode net-power contribution, shape `(n_freqs, n_modes)`
- `propagating_mask`, `evanescent_mask`: per-frequency modal type masks
- `forward_left`, `backward_left`, `forward_right`, `backward_right`: recovered modal wave coefficients
- `reflection_power`: reflected fundamental-mode power at the input port
- `power_balance`: `reflection + propagating + evanescent`

Mode names are not stored in the result file. If a `waveguides.WG` object is attached or passed
to plotting helpers, labels are reconstructed from `mode_ids`.

### Saving and loading results

Both result classes support lightweight NPZ serialization:

```python
analysis = pwmma.analyze_energy_coupling(chain, freqs, config, sections=[1, 2, 3])
analysis.save_npz("energy_coupling_chain.npz")

reloaded = pwmma.ChainEnergyCouplingResult.load_npz("energy_coupling_chain.npz")
window = reloaded.get_section(2)

window.save_npz("window_only.npz")
window2 = pwmma.SectionEnergyCoupling.load_npz("window_only.npz")
```

### Plotting helpers

Plot one section with modal detail:

```python
section = analysis.get_section(2)
fig, axes = pwmma.plot_section_energy_coupling(
    section,
    mode_threshold=0.04,
    title="Window Section Modal Energy Coupling",
)
pwmma.save_figure(fig, "window_section.png")
```

Compare multiple sections at a glance:

```python
fig, axes = pwmma.plot_chain_energy_overview(analysis, sections=[1, 2, 3])
pwmma.save_figure(fig, "energy_coupling_overview.png")
```

Useful convenience methods on `SectionEnergyCoupling` include:

- `dominant_mode_ids(threshold=...)`
- `max_power_balance_error()`
- `get_mode_labels(wg=...)`

## Matrix cache

Disk caching is off by default. To reuse coupling and end-face matrices across runs, set
`Config.cache` when constructing a solver or calling a sweep.

```python
cache = pwmma.CacheConfig(
    directory=".pwmma_cache",
    coupling="readwrite",
    surface_loss="readwrite",
)
config = pwmma.Config(nproc=8, cache=cache, junction_sigma=4.5e6)
```

| Policy | On a hit | On a miss |
|---|---|---|
| `off` | Compute without disk access | Compute without disk access |
| `read` | Reuse | Compute without saving |
| `write` | Recompute and replace | Compute and save |
| `readwrite` | Reuse | Compute and save |

The GUI exposes the same four policies independently for coupling matrices
(`coupling`) and Green integrals (`surface_loss`). The latter controls storage
only. A PEC step skips the end-face calculation even with caching enabled.

Each junction has a directory under `v2/<first two hash digits>/<geometry hash>/`.
The BLAKE2b-128 digest comes from canonical JSON. The readable `geometry.json`
records the topology, cross sections and signed relative displacement. Dimensions
and offsets round to the nearest nanometre **for lookup only**. For sub-nanometre
parameter studies, disable disk caching. Translating the entire junction preserves
the key. Length, permittivity, conductivity, frequency, mode counts and compute
device are excluded. Algorithm and basis revisions live under the geometry
directory, so a change to one integration rule can invalidate just its family.
Reduced bases include their reflection sectors in the geometry key. C and G
prefix reuse stays within the same basis.

```text
geometry.json
C/v1-b1-f64/1116x6090.npy
G/green-v1-b1-f64/6090.npy
```

Files contain real float64 data. Exact hits use a read-only memory map. On a
miss, a contained step looks only in the matching family directory and slices
the smallest matrix with enough modes on both axes. Reversing a contained
step transposes the coupling matrix and reuses the same end-face matrix.
Partially overlapping circular guides store both aperture projections together
in chain order and require an exact pair of mode counts for those projections.
Each end-face matrix can be sliced by its own guide's mode count, including
the separate left and right matrices of a partial overlap. Writers publish each
file atomically. Older flat cache files are ignored and left untouched.

```python
preview = pwmma.prune_cache(cache.directory, dry_run=True)
print(preview["removed"], preview["freed_bytes"])
# To apply the cleanup, call pwmma.prune_cache(cache.directory).
```

Pruning removes subsumed matrices in the current families and abandoned
temporary files older than 24 hours. It keeps incomparable truncations and
all distinct lens projection sizes.

## Logging

By default `pwmma` is completely silent. To enable internal status messages:

```python
import logging

logging.getLogger('pwmma').setLevel(logging.INFO)   # or DEBUG for more detail
logging.basicConfig(format='%(name)s [%(levelname)s] %(message)s')
```

| Level | Information shown |
|-------|------------------|
| `INFO` | Backend (GPU/CPU), precision, cache hit/miss |
| `DEBUG` | Waveguide types and mode counts, matrix shapes |
| `WARNING` | GPU requested but unavailable, fallback to CPU |

## API reference

### Primary workflow

| Symbol | Description |
|--------|-------------|
| `calc_spars_of_wgchain(chain, freqs, config, show_progress=True)` | Compute S-parameters for a waveguide chain across a frequency sweep |
| `analyze_energy_coupling(chain, freqs, config, sections=None, excitation_mode=0, show_progress=True)` | Recover per-mode net-power contributions on physical waveguide sections |
| `plot_section_energy_coupling(section, ...)` | Plot propagating/evanescent modal contributions for one section |
| `plot_chain_energy_overview(result, ...)` | Compare total propagating/evanescent power and balance error across sections |
| `save_figure(fig, path, dpi=160)` | Save a matplotlib figure and create parent directories if needed |
| `get_coupling_matrix(transition, config)` | Compute or load a coupling matrix or a pair of aperture projections |
| `get_surface_loss_matrices(transition, config)` | Return the left and right metal Gram matrices, with `None` on unexposed sides |

### Input structures

| Symbol | Description |
|--------|-------------|
| `Chain(wgs, sym=False)` | Sequence of waveguides; `sym=True` mirrors the chain about its centre |
| `Transition(wg1, wg2)` | A single waveguide junction |

### Configuration

| Symbol | Key fields |
|--------|-----------|
| `Config(nproc, use_gpu, use_double_precision, cache, junction_sigma, excitation_mode)` | BLAS thread budget, device, solver precision, cache, end-face conductivity and incident modes |
| `CacheConfig(directory, coupling, surface_loss)` | Matrix cache location and per-family policies |

### Mid-level numerical API (`pwmma.numerics`)

For research use when individual computation steps are needed:

| Symbol | Description |
|--------|-------------|
| `calc_coupling_matrix(transition, cnp=np)` | Raw coupling matrix or pair of aperture projections |
| `surface_gram(guide, other, cnp=np)` | Green boundary integral for the metal face seen by `guide` |
| `lens_projections(left, right, aperture_modes, radial_order, arc_order, cnp=np)` | Set explicit truncation and integration orders for a partially overlapping circular joint |
| `calc_scattering_matrix(cm, z1, z2, ...)` | Single-junction scattering matrix |
| `cascade_generalized_scattering_matrice(SA, SB, ...)` | Redheffer star product |
| `apply_propagation_factors_to_smatrix(...)` | Shift S-matrix reference planes |

### Utilities

| Symbol | Description |
|--------|-------------|
| `prune_cache(directory, dry_run=False)` | Preview or remove redundant matrix files |
| `detect_gpu_availability()` | Returns a dict of GPU availability checks (CuPy, nvidia-smi, etc.) |
