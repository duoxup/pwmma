"""Select transverse reflection sectors for first-mode incidence."""

from copy import copy

import numpy as np

from ..inputs import Chain
from ..utils import center_offset

# Unit-normalized C is built in FP64. Centered rectangle integrals leave
# roundoff in forbidden overlaps, even after conversion to complex64.
_ZERO_TOL = 64 * np.finfo(np.float64).eps


def _sector(guide, mode):
    """Two reflection bits in the rectangular (m mod 2, n mod 2) convention."""
    if guide.cross_tag == "rec":
        return mode.mode_num1 % 2, mode.mode_num2 % 2
    # TE cosine and TM sine share a sector. The other pair flips both
    # reflection signs because the TE and TM potentials have opposite parity.
    y = int(mode.mode_type != mode.polar_dir)
    return (mode.mode_num1 % 2) ^ y, y


def first_mode_basis(chain, cms, cnp):
    """Return an internal chain, optional supplied C blocks and port row maps.

    The two incident modes can belong to different sectors. Keep their union
    throughout, in original order, so column zero stays first at either port.
    """
    full = chain, cms, None
    guides = chain.wgs
    if any(
        w.cross_tag not in ("rec", "cir") or center_offset(w, guides[0]) != (0, 0) for w in guides
    ):
        return full
    ports = (guides[0], guides[0] if chain.sym else guides[-1])
    sectors = {_sector(w, w.mode_info_list[0]) for w in ports}
    masks = [np.array([_sector(w, m) in sectors for m in w.mode_info_list]) for w in guides]
    if any(not mask.any() for mask in masks) or all(mask.all() for mask in masks):
        return full

    indices = [np.flatnonzero(mask) for mask in masks]
    if cms is not None:
        # Supplied matrices can couple modes that geometry alone would exclude.
        keep = [cnp.asarray(mask) for mask in masks]
        if any(
            cnp.any((a[:, None] != b[None, :]) & (cnp.abs(cm) > _ZERO_TOL))
            for cm, a, b in zip(cms, keep, keep[1:])
        ):
            return full
        idx = [cnp.asarray(i) for i in indices]
        cms = [cm[cnp.ix_(a, b)] for cm, a, b in zip(cms, idx, idx[1:])]

    basis = []
    for w, rows in zip(guides, indices):
        reduced = copy(w)
        reduced.mode_info_list = [w.mode_info_list[i] for i in rows]
        reduced.N = len(rows)
        vars(reduced).pop("_mode_arrays_cache", None)
        reduced._pwmma_sectors = sorted(f"{x}{y}" for x, y in sectors)
        basis.append(reduced)
    rows = (indices[0], indices[0] if chain.sym else indices[-1])
    return Chain(basis, sym=chain.sym), cms, rows
