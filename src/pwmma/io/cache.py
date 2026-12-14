"""Geometry-indexed NumPy matrix cache. Only explicit pruning visits other geometries."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np

from ..config import CacheConfig, CacheMode
from ..gpu import as_numpy
from ..inputs import Transition
from ..numerics.cm_lens import ApertureProjections, Coupling
from ..utils import judge_cross_section_containment
from .geometry import SCHEMA, geometry_hash, geometry_metadata

logger = logging.getLogger(__name__)

# Bump only the affected algorithm when its integration rules change.
# A change to mode ordering or normalization invalidates all families.
_BASIS = "b1"
_C = f"C/v1-{_BASIS}-f64"
_LENS = f"C/lens-v1-{_BASIS}-f64"
_G = f"G/green-v1-{_BASIS}-f64"
_TMP = ".pwmma-tmp-"


@contextmanager
def _atomic_write(path: Path) -> Iterator[BinaryIO]:
    """Publish a complete file on the same filesystem, even with concurrent writers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=_TMP, dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            yield stream
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _read_metadata(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _entries(folder: Path, ndim: int) -> Iterator[tuple[tuple[int, ...], Path]]:
    """List just the mode counts for one geometry, algorithm and precision."""
    pattern = r"([1-9][0-9]*)\.npy" if ndim == 1 else r"([1-9][0-9]*)x([1-9][0-9]*)\.npy"
    if folder.is_dir():
        for path in folder.iterdir():
            match = re.fullmatch(pattern, path.name)
            if match and not path.is_symlink() and path.is_file():
                yield tuple(map(int, match.groups())), path


def _load(path: Path, modes: tuple[int, ...], lens: bool = False) -> Coupling | None:
    try:
        array = np.lib.format.open_memmap(path, mode="r")
    except (FileNotFoundError, ValueError, EOFError):
        return None
    if array.dtype != np.float64 or array.ndim != 2:
        return None
    if lens:
        n1, n2 = modes
        if array.shape[0] != n1 + n2 or not 0 < array.shape[1] <= min(n1, n2):
            return None
        return ApertureProjections(array[:n1], array[n1:])
    if array.shape == (modes[0], modes[-1]):
        return array
    return None


def _lookup(path: Path, modes: tuple[int, ...], lens: bool) -> Coupling | None:
    exact = _load(path, modes, lens)
    if exact is not None or lens:
        return exact
    candidates = (
        (size[0] * size[-1], size, file)
        for size, file in _entries(path.parent, len(modes))
        if file != path and all(n >= want for n, want in zip(size, modes))
    )
    for _, size, file in sorted(candidates):
        matrix = _load(file, size)
        if matrix is not None:
            return matrix[: modes[0], : modes[-1]]
    return None


def _cached(
    root: str | Path,
    policy: CacheMode,
    metadata: dict,
    family: str,
    modes: tuple[int, ...],
    compute: Callable[[], Coupling],
) -> Coupling:
    digest = geometry_hash(metadata)
    folder = Path(root) / f"v{SCHEMA}" / digest[:2] / digest
    manifest = folder / "geometry.json"
    target = folder / family / ("x".join(map(str, modes)) + ".npy")
    stored = _read_metadata(manifest)
    if stored is not None and stored != metadata:
        # Never associate existing matrices with a different geometry.
        logger.warning("Ignoring inconsistent cache metadata at %s", manifest)
        return compute()
    if policy in ("read", "readwrite") and stored is not None:
        result = _lookup(target, modes, family == _LENS)
        if result is not None:
            logger.info("Matrix cache hit for %s", target)
            return result

    logger.info("Computing matrix for %s", target)
    result = compute()
    if policy in ("write", "readwrite"):
        if stored is None:
            with _atomic_write(manifest) as stream:
                stream.write((json.dumps(metadata, sort_keys=True, indent=2) + "\n").encode())
        # Both sides of a common aperture must be published together.
        if isinstance(result, ApertureProjections):
            array = np.vstack([as_numpy(block) for block in result])
        else:
            array = as_numpy(result)
        with _atomic_write(target) as stream:
            np.save(stream, np.asarray(array, dtype=np.float64), allow_pickle=False)
    return result


def cached_coupling(
    transition: Transition, cache: CacheConfig, compute: Callable[[], Coupling]
) -> Coupling:
    """Cache C in aperture-first order, or both lens projections in chain order."""
    if cache.coupling == "off":
        return compute()
    meta = geometry_metadata(transition)
    family = _LENS if meta["geometry_type"] == "lens" else _C
    modes = (transition.wg1.N, transition.wg2.N)
    return _cached(cache.directory, cache.coupling, meta, family, modes, compute)


def cached_surface_loss(
    transition: Transition,
    cache: CacheConfig,
    compute: Callable[[], np.ndarray],
    *,
    side: Literal["left", "right"] | None = None,
) -> np.ndarray:
    """Cache a real Green Gram matrix. Only the metal-bearing guide's N matters."""
    if cache.surface_loss == "off":
        return compute()
    meta = geometry_metadata(transition)
    if meta["geometry_type"] == "lens":
        if side not in ("left", "right"):
            raise ValueError("A lens requires side='left' or 'right'.")
        outer = transition.wg1 if side == "left" else transition.wg2
        family = f"{_G}/{side}"
    else:
        if side is not None:
            raise ValueError("A contained step has only one metal face.")
        outer = (
            transition.wg1 if judge_cross_section_containment(transition) == 2 else transition.wg2
        )
        family = _G
    return _cached(cache.directory, cache.surface_loss, meta, family, (outer.N,), compute)


def _redundant(folder: Path, ndim: int) -> Iterator[tuple[Path, bool]]:
    """Descending rows leave just the largest column count seen so far to check."""
    max_cols = 0
    for size, path in sorted(_entries(folder, ndim), reverse=True):
        if _load(path, size) is None:
            continue  # Invalid larger matrices must never retire a good smaller one.
        yield path, size[-1] <= max_cols
        max_cols = max(max_cols, size[-1])


def prune_cache(directory: str | Path, *, dry_run: bool = False) -> dict:
    """Remove subsumed C/G matrices and abandoned temporary files from this schema."""
    root = Path(directory)
    summary = {"removed": [], "temp_removed": [], "kept": 0, "freed_bytes": 0}
    stale_before = time.time() - 86400  # Avoid racing active writers.

    def drop(path: Path, bucket: str) -> None:
        try:
            size = path.stat().st_size
            if not dry_run:
                path.unlink()
        except FileNotFoundError:
            return
        summary[bucket].append(str(path.relative_to(root)))
        summary["freed_bytes"] += size

    def clean_temps(folder: Path) -> None:
        for path in folder.glob(_TMP + "*"):
            try:
                if not path.is_symlink() and path.is_file() and path.stat().st_mtime < stale_before:
                    drop(path, "temp_removed")
            except FileNotFoundError:
                continue

    schema = root / f"v{SCHEMA}"
    if schema.is_symlink():
        return summary
    for folder in schema.glob("*/*"):
        if not re.fullmatch("[0-9a-f]{32}", folder.name) or folder.parent.name != folder.name[:2]:
            continue
        if folder.is_symlink() or folder.parent.is_symlink() or not folder.is_dir():
            continue
        clean_temps(folder)
        meta = _read_metadata(folder / "geometry.json")
        if not meta or meta.get("schema_version") != SCHEMA or geometry_hash(meta) != folder.name:
            continue
        if meta["geometry_type"] == "lens":
            families = (_LENS, f"{_G}/left", f"{_G}/right")
        else:
            families = (_C, _G)
        for family in families:
            group = folder / family
            if not group.is_dir() or group.resolve() != folder.resolve() / family:
                continue
            clean_temps(group)
            if family == _LENS:
                # Modes determine the aperture basis. No shape dominates another.
                summary["kept"] += sum(1 for _ in _entries(group, 2))
                continue
            for path, redundant in _redundant(group, 2 if family == _C else 1):
                if redundant:
                    drop(path, "removed")
                else:
                    summary["kept"] += 1
    return summary
