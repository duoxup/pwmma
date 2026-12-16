"""Batch the conserved azimuthal orders of contiguous coaxial circular guides."""

from __future__ import annotations

import numpy as np

from ..utils import center_offset
from .gsm import (
    calc_scattering_matrix_sl_elim_l,
    cascade_generalized_scattering_matrice,
    loaded_expansion,
    loaded_reflection,
)

# Small dense systems avoid packing and batched solver overhead.
_MIN_CPU_SIZE = 96
_MIN_GPU_SIZE = 256


def orders(guide):
    return np.fromiter((m.mode_num1 for m in guide.mode_info_list), dtype=int, count=guide.N)


def preserves_orders(left, right, cm, cnp):
    """Check supplied couplings too. The analytic coaxial kernel has exact zeros."""
    if left.cross_tag != "cir" or right.cross_tag != "cir" or center_offset(left, right) != (0, 0):
        return False
    different = cnp.asarray(orders(left))[:, None] != cnp.asarray(orders(right))[None, :]
    return not cnp.any(different & (cm != 0))


class _Basis:
    """Rows of original mode indices, padded to one common width per guide."""

    def __init__(self, q, shared, cnp):
        rows = [np.flatnonzero(q == order) for order in shared]
        ids = np.full((len(rows), max(map(len, rows))), -1, dtype=np.int32)
        for k, row in enumerate(rows):
            ids[k, : len(row)] = row
        self.ids = ids
        self.index = cnp.asarray(ids.clip(min=0))
        self.valid = cnp.asarray(ids >= 0)
        self.size = len(q)

    def extract(self, matrix, other):
        values = matrix[self.index[:, :, None], other.index[:, None, :]]
        return values * self.valid[:, :, None] * other.valid[:, None, :]

    def scatter(self, other, cnp):
        """Prepare only the valid, same-order entries of a run boundary."""
        a, b = self.ids, other.ids
        q, i, j = np.nonzero((a[:, :, None] >= 0) & (b[:, None, :] >= 0))
        row, col, q, i, j = map(cnp.asarray, (a[q, i], b[q, j], q, i, j))

        def unpack(matrix):
            shape = matrix.shape[:-3] + (self.size, other.size)
            out = cnp.zeros(shape, dtype=matrix.dtype)
            # Convert from the internal junction convention once at the boundary.
            out[..., row, col] = matrix[..., q, i, j].conj()
            return out

        return unpack


class CoaxialRun:
    """One run spans junctions [start, stop) and guides [start, stop]."""

    def __init__(self, chain, start, stop, cms, faces, contractions, cnp):
        self.start, self.stop = start, stop
        self.cnp = cnp
        qs = [orders(w) for w in chain.wgs[start : stop + 1]]
        shared = np.unique(np.concatenate(qs))
        self.bases = [_Basis(q, shared, cnp) for q in qs]
        self.steps = []
        for i, (left, right) in enumerate(zip(self.bases, self.bases[1:]), start):
            contract = contractions[i]
            small, large = (right, left) if contract else (left, right)
            cm = small.extract(cms[i].T if contract else cms[i], large)
            gram = None
            if faces[i] is not None:
                gram = large.extract(faces[i][0 if contract else 1], large)
            self.steps.append((cm, gram, contract))

        first, last = self.bases[0], self.bases[-1]
        self.unpack_left = first.scatter(first, cnp)
        if not (chain.sym and stop == chain.n_wgs - 1):
            self.unpack_cross = first.scatter(last, cnp)
            self.unpack_right = last.scatter(last, cnp)

    def _inputs(self, z, p):
        # A padded mode has zero overlap and propagation. Unit impedance
        # keeps the normalization finite and padded solve rows invertible.
        zs, ps = [], []
        for i, basis in enumerate(self.bases, self.start):
            zs.append(self.cnp.where(basis.valid, z[i][basis.index], 1))
            ps.append(p[i][basis.index].conj() * basis.valid)
        return zs, ps

    def _step(self, k, zs, wall, load=None):
        cm, gram, contract = self.steps[k]
        left, right = zs[k : k + 2]
        small, large = (right, left) if contract else (left, right)
        if load is not None and not contract:
            return loaded_expansion(
                cm, small, large, load, cnp=self.cnp, gram=gram, surface_impedance=wall
            )
        step = calc_scattering_matrix_sl_elim_l(
            cm,
            small,
            large,
            cnp=self.cnp,
            dtype=cm.dtype,
            conjugate_output=False,
            gram=gram,
            surface_impedance=wall,
        )
        if contract:
            step = step[::-1]
        return step if load is None else loaded_reflection(step, load, cnp=self.cnp)

    def scattering(self, z, p, walls):
        """Cascade by order, then restore the two dense run ports."""
        zs, ps = self._inputs(z, p)
        network = self._step(0, zs, walls[0])
        for k in range(1, len(self.steps)):
            network = cascade_generalized_scattering_matrice(
                network, self._step(k, zs, walls[k]), p_int=ps[k], cnp=self.cnp
            )
        a, b, c, d = network
        return (
            self.unpack_left(a),
            self.unpack_cross(b),
            self.unpack_cross(c.swapaxes(-1, -2)).T,
            self.unpack_right(d),
        )

    def reflections(self, z, p, walls):
        """Terminate the mirror plane and propagate both parities back by order."""
        zs, ps = self._inputs(z, p)
        last = ps[-1]
        load = self.cnp.stack((last, -last))[..., None] * self.cnp.eye(
            last.shape[-1], dtype=last.dtype
        )
        for k in reversed(range(len(self.steps))):
            load = self._step(k, zs, walls[k], load)
            if k:
                shift = ps[k]
                load = shift[..., None] * load * shift[:, None, :]
        return self.unpack_left(load)


def prepare_runs(chain, cms, faces, contractions, cnp):
    """Find maximal independent runs, splitting at every order-mixing junction."""
    limit = _MIN_CPU_SIZE if cnp is np else _MIN_GPU_SIZE
    guides = chain.wgs
    if max(w.N for w in guides) < limit:
        return
    end = len(cms)
    # Keep the special least-squares treatment of a zero-length PEC centre.
    if chain.sym and guides[-1].l == 0 and faces[-1] is None and not contractions[-1]:
        end -= 1
    start = 0
    for stop in range(end + 1):
        if stop < end and preserves_orders(guides[stop], guides[stop + 1], cms[stop], cnp):
            continue
        if stop > start:
            size = max(w.N for w in guides[start : stop + 1])
            single_center = chain.sym and stop == len(cms) and stop == start + 1
            if single_center and not contractions[start]:
                # The CPU has a compact per-order centre solve. PEC can
                # already eliminate the centre on the smaller side.
                if cnp is np:
                    return
                if faces[start] is None:
                    size = min(guides[start].N, guides[stop].N)
            if size >= limit:
                yield CoaxialRun(chain, start, stop, cms, faces, contractions, cnp)
        start = stop + 1
