"""Matrix cache contracts, including geometry equivalence and safe partial reuse."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from waveguides import CirWG, RecWG

import pwmma
from pwmma.io import cache, cached_coupling, cached_surface_loss
from pwmma.io.geometry import geometry_hash, geometry_metadata


def step(n=10, m=15, *, dx=50e-6, origin=0.0):
    return pwmma.Transition(
        CirWG(r=0.328e-3, N=n, x0=origin + dx), CirWG(r=0.766e-3, N=m, x0=origin)
    )


def cfg(directory, mode="readwrite", surface_loss="off"):
    return pwmma.Config(
        use_gpu=False, nproc=1, cache=pwmma.CacheConfig(directory, mode, surface_loss)
    )


def fail(*args):
    pytest.fail("Unexpected matrix computation")


def test_canonical_geometry():
    t = step()
    key = geometry_metadata(t)
    assert key == {
        "schema_version": 2,
        "geometry_type": "contained",
        "length_unit": "nm",
        "aperture": {"shape": "circular", "radius": 328000},
        "outer": {"shape": "circular", "radius": 766000},
        "offset": {"dx": 50000, "dy": 0},
    }
    other = step(20, 90, origin=1e-3)
    other.wg1.r += 1e-18
    other.wg2.sigma, other.wg2.l, other.wg2.er = 4.5e6, 0.6, 5.68
    assert geometry_metadata(other) == geometry_metadata(t.swap()) == key
    assert geometry_hash(dict(reversed(list(key.items())))) == geometry_hash(key)
    assert geometry_metadata(step(dx=-50e-6)) != key
    assert geometry_metadata(step(dx=50.1e-6)) != key
    other.wg2.r += 0.1e-6
    assert geometry_metadata(other) != key


def test_rectangular_quantization_and_shape():
    t = pwmma.Transition(RecWG(a=0.381e-3, b=0.1905e-3), step().wg2)
    key = geometry_metadata(t)
    assert key["aperture"] == {"shape": "rectangular", "a": 381000, "b": 190500}
    t.wg1.a += 1e-18
    t.wg1.b -= 1e-18
    assert geometry_metadata(t) == key
    assert geometry_metadata(step(dx=0)) != key


def test_topology_is_classified_before_rounding():
    contained = geometry_metadata(step(dx=438e-6 - 1e-10))
    lens = geometry_metadata(step(dx=438e-6 + 1e-10))
    assert contained["offset"] == lens["offset"]
    assert contained["geometry_type"] == "contained"
    assert lens["geometry_type"] == "lens"
    assert geometry_hash(contained) != geometry_hash(lens)


def test_invalid_configuration():
    for kwargs in (dict(coupling="r"), dict(surface_loss="read+write"), dict(directory=" ")):
        with pytest.raises(ValueError):
            pwmma.CacheConfig(**kwargs)


@pytest.mark.parametrize(
    "mode,reads,writes",
    [
        ("off", False, False),
        ("read", True, False),
        ("write", False, True),
        ("readwrite", True, True),
    ],
)
def test_modes(tmp_path, mode, reads, writes):
    root = tmp_path / "cache"
    t = step()

    def fetch(policy, value):
        return cached_coupling(t, cfg(root, policy).cache, lambda: np.full((10, 15), float(value)))

    assert fetch(mode, 1)[0, 0] == 1
    assert root.exists() == writes
    fetch("write", 2)
    assert fetch(mode, 3)[0, 0] == (2 if reads else 3)
    assert fetch("read", 4)[0, 0] == (3 if mode == "write" else 2)


def test_exact_hit_paths_and_device_independence(tmp_path, monkeypatch):
    t = step()
    config = cfg(tmp_path)
    expected = pwmma.get_coupling_matrix(t, config)
    meta = geometry_metadata(t)
    digest = geometry_hash(meta)
    directory = tmp_path / "v2" / digest[:2] / digest
    assert json.loads((directory / "geometry.json").read_text()) == meta
    files = list(directory.rglob("*.npy"))
    assert len(files) == 1 and files[0].name == "10x15.npy"
    assert np.load(files[0]).dtype == np.float64
    monkeypatch.setattr(cache, "_entries", fail)
    monkeypatch.setattr("pwmma.coupling_matrix.calc_coupling_matrix", fail)
    config.use_double_precision = True
    got = pwmma.get_coupling_matrix(step(origin=1e-3).swap(), config)
    assert isinstance(got, np.memmap) and not got.flags.writeable
    np.testing.assert_array_equal(got, expected.T)
    config.use_gpu = True
    device_hit = pwmma.get_coupling_matrix(t.swap(), config)
    np.testing.assert_array_equal(pwmma.gpu.as_numpy(device_hit), expected.T)


def test_submatrix_reuse_is_local_and_smallest(tmp_path, monkeypatch):
    config = cfg(tmp_path)
    small = pwmma.get_coupling_matrix(step(), pwmma.Config(use_gpu=False))
    for n, m in [(20, 30), (15, 22), (40, 12)]:
        big = pwmma.get_coupling_matrix(step(n, m), cfg(tmp_path, "write"))
        if m == 22:
            np.testing.assert_allclose(big[:10, :15], small)
    before = list(tmp_path.rglob("*.npy"))
    visited = []
    iterdir = Path.iterdir

    def record(folder):
        visited.append(folder)
        return iterdir(folder)

    monkeypatch.setattr(Path, "iterdir", record)
    monkeypatch.setattr("pwmma.coupling_matrix.calc_coupling_matrix", fail)
    got = pwmma.get_coupling_matrix(step(), config)
    np.testing.assert_allclose(got, small)
    assert Path(got.filename).name == "15x22.npy"
    assert visited == [before[0].parent]
    assert set(tmp_path.rglob("*.npy")) == set(before)


def test_incomparable_shape_is_a_miss(tmp_path):
    c = cfg(tmp_path)
    pwmma.get_coupling_matrix(step(10, 30), c)
    actual = pwmma.get_coupling_matrix(step(20, 15), c)
    assert actual.shape == (20, 15)
    assert len(list(tmp_path.rglob("*.npy"))) == 2


def test_surface_loss_independent_policy_and_outer_truncation(tmp_path):
    t = step()
    c = cfg(tmp_path, "off", "readwrite")
    pwmma.get_coupling_matrix(t, c)
    assert not list(tmp_path.iterdir())
    expected = np.diag(np.linspace(0, 1, 15))
    cached_surface_loss(t, c.cache, lambda: expected)
    result = cached_surface_loss(step(7, 12).swap(), c.cache, fail)
    np.testing.assert_array_equal(result, expected[:12, :12])
    other = cfg(tmp_path)
    pwmma.get_coupling_matrix(t, other)
    assert len(list(tmp_path.rglob("geometry.json"))) == 1
    assert {p.name for p in tmp_path.rglob("*.npy")} == {"10x15.npy", "15.npy"}
    assert cached_surface_loss(t, other.cache, lambda: expected) is expected


def test_lens_g_distinguishes_two_faces(tmp_path):
    lens = step(10, 10, dx=500e-6)
    c = cfg(tmp_path, surface_loss="readwrite").cache
    with pytest.raises(ValueError, match="side"):
        cached_surface_loss(lens, c, fail)
    for side, scale in (("left", 0.1), ("right", 0.2)):
        cached_surface_loss(lens, c, lambda: np.eye(10) * scale, side=side)
    for side, scale in (("left", 0.1), ("right", 0.2)):
        assert cached_surface_loss(lens, c, fail, side=side)[0, 0] == scale
    assert pwmma.prune_cache(tmp_path)["kept"] == 2


def test_corrupt_cache_is_never_returned(tmp_path):
    c = cfg(tmp_path)
    expected = pwmma.get_coupling_matrix(step(), c)
    path = next(tmp_path.rglob("*.npy"))
    for corrupt in (np.zeros((1, 2)), np.zeros((10, 15), dtype=np.float32), b"partial"):
        if isinstance(corrupt, bytes):
            path.write_bytes(corrupt)
        else:
            np.save(path, corrupt)
        np.testing.assert_array_equal(pwmma.get_coupling_matrix(step(), c), expected)
        np.testing.assert_array_equal(np.load(path), expected)
    manifest = next(tmp_path.rglob("geometry.json"))
    manifest.write_text("{}")
    np.save(path, np.zeros((10, 15)))
    np.testing.assert_array_equal(pwmma.get_coupling_matrix(step(), c), expected)
    assert manifest.read_text() == "{}"


def test_algorithm_versions_independent(tmp_path, monkeypatch):
    c = cfg(tmp_path, surface_loss="readwrite").cache
    t = step()
    cached_surface_loss(t, c, lambda: np.eye(15))
    cached_coupling(t, c, lambda: np.ones((10, 15)))
    monkeypatch.setattr(cache, "_C", "C/v2-b1-f64")
    assert not cached_coupling(t, c, lambda: np.zeros((10, 15))).any()
    assert cached_surface_loss(t, c, fail)[0, 0] == 1
    assert len(list(tmp_path.rglob("*.npy"))) == 3


def test_atomic_write_failure_and_concurrent_writers(tmp_path, monkeypatch):
    c = cfg(tmp_path, "write").cache
    t = step()

    def save(value):
        cached_coupling(t, c, lambda: np.full((10, 15), float(value)))

    with ThreadPoolExecutor(max_workers=4) as threads:
        list(threads.map(save, range(12)))
    path = next(tmp_path.rglob("*.npy"))
    before = np.load(path)
    assert len(np.unique(before)) == 1

    def broken(stream, *args, **kwargs):
        stream.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(np, "save", broken)
    with pytest.raises(OSError, match="disk full"):
        save(42)
    np.testing.assert_array_equal(np.load(path), before)
    assert not list(tmp_path.rglob(cache._TMP + "*"))


def test_prune_groups_dry_run_and_temps(tmp_path):
    c = cfg(tmp_path, surface_loss="write")
    for n, m in [(10, 15), (20, 30), (25, 12)]:
        pwmma.get_coupling_matrix(step(n, m), c)
        cached_surface_loss(step(n, m), c.cache, lambda: np.eye(m))
    pwmma.get_coupling_matrix(step(5, 6, dx=-50e-6), c)
    base = next(tmp_path.rglob("10x15.npy")).parent
    stale = base / (cache._TMP + "old")
    stale.write_bytes(b"interrupted")
    os.utime(stale, (0, 0))
    fresh = base / (cache._TMP + "recent")
    fresh.touch()
    unrelated = base / "keep.txt"
    unrelated.touch()
    legacy = tmp_path / "cir_r0.328_n1_&_cir_r0.766_n2.npy"
    legacy.touch()
    before = pwmma.prune_cache(tmp_path, dry_run=True)
    assert len(list(tmp_path.rglob("*.npy"))) == 8 and stale.exists()
    assert {Path(p).name for p in before["removed"]} == {"10x15.npy", "12.npy", "15.npy"}
    assert before["kept"] == 4 and before["freed_bytes"] > 0
    assert pwmma.prune_cache(tmp_path) == before
    assert fresh.exists() and unrelated.exists() and legacy.exists() and not stale.exists()
    assert pwmma.prune_cache(tmp_path)["removed"] == []
    assert pwmma.prune_cache(tmp_path / "missing")["kept"] == 0
