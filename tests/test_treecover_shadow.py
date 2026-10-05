"""
Unit tests for shadowingfunction_wallheight_23_treecover (Lambert-Beer
vegetation transmissivity), numpy and torch versions.

All scenes are synthetic arrays, so these tests need no input files and run
in a few seconds:

    python -m pytest -q --no-cov tests/test_treecover_shadow.py
"""

from pathlib import Path
import sys

import numpy as np
import pytest

# Project root: adding /src allows Python to find 'umep_solweig' as a package
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from umep_solweig.util.SEBESOLWEIGCommonFiles import (
    shadowingfunction_wallheight_23 as shadow_np,
)

try:
    import torch
    from umep_solweig.util.SEBESOLWEIGCommonFiles import (
        shadowingfunction_wallheight_23_torch as shadow_torch,
    )

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# sun positions (azimuth, altitude) in degrees
ANGLES = [(180, 30), (135, 45), (200, 55), (90, 20), (247, 62), (10, 75)]
OVERHEAD = [(0, 90), (123, 90)]

LUT = {1: {"LAD": 0.8, "G": 0.5}, 2: {"LAD": 1.7}}  # id 2 uses the default G


# ---------------------------------------------------------------------------
# Synthetic scenes
# ---------------------------------------------------------------------------
def _slab_scene(n=101, ground=10.0, base=3.0, top=10.0):
    """Flat ground covered completely by one canopy layer (base to top)."""
    a = np.full((n, n), ground)
    vegdem = a + top
    vegdem2 = a + base if base > 0 else np.zeros((n, n))
    bush = np.logical_not(vegdem2 * vegdem) * vegdem
    zeros = np.zeros((n, n))
    return {
        "a": a,
        "vegdem": vegdem,
        "vegdem2": vegdem2,
        "bush": bush,
        "walls": zeros,
        "aspect": zeros,
        "amaxvalue": top,
        "treecover": np.ones((n, n), dtype=np.int16),
    }


def _city_scene(n=70):
    """
    Sloping ground with two buildings, an ellipsoid tree (id 1) and a
    box-shaped tree (id 2). All ground heights are exact in float32.
    """
    rows, cols = np.mgrid[0:n, 0:n]
    a = 10.0 + 0.0625 * rows
    a[8:18, 40:55] += 15.0
    a[50:60, 10:20] += 8.0

    top = np.zeros((n, n))  # crown top above ground
    base = np.zeros((n, n))  # crown base above ground
    treecover = np.zeros((n, n), dtype=np.int16)

    d2 = (cols - 30.0) ** 2 + (rows - 32.0) ** 2
    inside = d2 < 6.0**2
    half_depth = 4.0 * np.sqrt(np.clip(1.0 - d2 / 6.0**2, 0.0, None))
    top[inside] = 9.0 + half_depth[inside]
    base[inside] = 9.0 - half_depth[inside]
    treecover[inside] = 1

    top[45:52, 45:53] = 11.0
    base[45:52, 45:53] = 4.0
    treecover[45:52, 45:53] = 2

    vegdem = np.where(top > 0, a + top, 0.0)
    vegdem2 = np.where(base > 0, a + base, 0.0)
    bush = np.logical_not(vegdem2 * vegdem) * vegdem

    walls = np.zeros((n, n))
    walls[18, 40:55] = 15.0
    aspect = np.zeros((n, n))
    aspect[18, 40:55] = np.pi

    return {
        "a": a,
        "vegdem": vegdem,
        "vegdem2": vegdem2,
        "bush": bush,
        "walls": walls,
        "aspect": aspect,
        "amaxvalue": float(a.max() - a.min()),
        "treecover": treecover,
        "crown_depth": top - base,
    }


def _run_np(scene, azimuth, altitude, scale=1.0, wall_scheme=False, **kwargs):
    args = [
        scene["a"].copy(),
        scene["vegdem"].copy(),
        scene["vegdem2"].copy(),
        float(azimuth),
        float(altitude),
        scale,
        scene["amaxvalue"],
        scene["bush"],
        scene["walls"],
        scene["aspect"],
    ]
    if wall_scheme:
        args += [scene["walls"].copy(), scene["aspect"].copy()]
    return args, kwargs


def _treecover_np(scene, azimuth, altitude, lut=LUT, **kwargs):
    args, kwargs = _run_np(scene, azimuth, altitude, **kwargs)
    return shadow_np.shadowingfunction_wallheight_23_treecover(
        *args, treecover=scene["treecover"], treecover_lut=lut
    )


def _interior(n, top, altitude, scale):
    """Pixels whose ray leaves the canopy layer before it leaves the grid."""
    margin = int(np.ceil(top / np.tan(np.deg2rad(altitude)) * scale)) + 3
    return (slice(margin, n - margin), slice(margin, n - margin))


# ---------------------------------------------------------------------------
# numpy
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("wall_scheme", [False, True])
def test_without_treecover_returns_baseline_output(wall_scheme):
    scene = _city_scene()
    args, _ = _run_np(scene, 200, 55, wall_scheme=wall_scheme)
    expected = shadow_np.shadowingfunction_wallheight_23(*args)
    args, _ = _run_np(scene, 200, 55, wall_scheme=wall_scheme)
    result = shadow_np.shadowingfunction_wallheight_23_treecover(*args)

    assert len(result) == len(expected) == (9 if wall_scheme else 8)
    for res, exp in zip(result, expected):
        np.testing.assert_array_equal(res, exp)


@pytest.mark.parametrize("azimuth,altitude", ANGLES + OVERHEAD)
@pytest.mark.parametrize("wall_scheme", [False, True])
def test_shadow_outputs_identical_to_baseline(azimuth, altitude, wall_scheme):
    """Tree cover only adds outputs; it never changes the shadow casting."""
    scene = _city_scene()
    args, _ = _run_np(scene, azimuth, altitude, wall_scheme=wall_scheme)
    expected = shadow_np.shadowingfunction_wallheight_23(*args)
    result = _treecover_np(scene, azimuth, altitude, wall_scheme=wall_scheme)

    assert len(result) == len(expected) + 2
    for res, exp in zip(result, expected):
        np.testing.assert_array_equal(res, exp)


@pytest.mark.parametrize("azimuth,altitude", ANGLES)
@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_slab_canopy_matches_analytic_solution(azimuth, altitude, scale):
    """Below a uniform canopy layer: L = depth / sin(alt), T = exp(-G*LAD*L)."""
    base, top, lad, g = 3.0, 10.0, 0.6, 0.5
    scene = _slab_scene(base=base, top=top)
    args, _ = _run_np(scene, azimuth, altitude, scale=scale)
    vegsh, *_, transmissivity, path = (
        shadow_np.shadowingfunction_wallheight_23_treecover(
            *args,
            treecover=scene["treecover"],
            treecover_lut={1: {"LAD": lad, "G": g}},
        )
    )

    inner = _interior(scene["a"].shape[0], top, altitude, scale)
    expected_path = (top - base) / np.sin(np.deg2rad(altitude))
    np.testing.assert_array_equal(vegsh[inner], 0.0)
    np.testing.assert_allclose(path[inner], expected_path, rtol=1e-9)
    np.testing.assert_allclose(
        transmissivity[inner], np.exp(-g * lad * expected_path), rtol=1e-9
    )


def test_tree_classes_default_g_and_debug_output():
    """Two classes side by side; rays from the south stay in their column."""
    base, top, altitude = 3.0, 10.0, 40
    scene = _slab_scene(base=base, top=top)
    n = scene["a"].shape[0]
    scene["treecover"][:, n // 2 :] = 2
    lut = {1: {"LAD": 0.5, "G": 0.4}, 2: {"LAD": 2.0}}

    args, _ = _run_np(scene, 180, altitude)
    *_, transmissivity, path, per_tree = (
        shadow_np.shadowingfunction_wallheight_23_treecover(
            *args, treecover=scene["treecover"], treecover_lut=lut, debug=True
        )
    )

    inner_rows = _interior(n, top, altitude, 1.0)[0]
    left = (inner_rows, slice(0, n // 2))
    right = (inner_rows, slice(n // 2, n))
    expected_path = (top - base) / np.sin(np.deg2rad(altitude))

    np.testing.assert_allclose(
        transmissivity[left], np.exp(-0.4 * 0.5 * expected_path), rtol=1e-9
    )
    np.testing.assert_allclose(  # G defaults to 0.5
        transmissivity[right], np.exp(-0.5 * 2.0 * expected_path), rtol=1e-9
    )

    assert sorted(per_tree) == [1, 2]
    np.testing.assert_allclose(per_tree[1] + per_tree[2], path, atol=1e-12)
    np.testing.assert_allclose(per_tree[1][left], expected_path, rtol=1e-9)
    np.testing.assert_array_equal(per_tree[1][right], 0.0)
    np.testing.assert_array_equal(per_tree[2][left], 0.0)


@pytest.mark.parametrize("azimuth,altitude", OVERHEAD)
def test_overhead_sun_uses_vertical_crown_depth(azimuth, altitude):
    scene = _city_scene()
    vegsh, *_, transmissivity, path = _treecover_np(scene, azimuth, altitude)

    assert np.isfinite(path).all() and np.isfinite(transmissivity).all()
    np.testing.assert_allclose(path, scene["crown_depth"], atol=1e-9)

    kcoef = np.where(scene["treecover"] == 1, 0.5 * 0.8, 0.5 * 1.7)
    expected = np.where(vegsh == 0, np.exp(-kcoef * scene["crown_depth"]), 1.0)
    np.testing.assert_allclose(transmissivity, expected, rtol=1e-9)


@pytest.mark.parametrize("azimuth,altitude", ANGLES)
def test_transmissivity_is_one_outside_vegetation_shadow(azimuth, altitude):
    scene = _city_scene()
    vegsh, *_, transmissivity, path = _treecover_np(scene, azimuth, altitude)

    assert (transmissivity > 0.0).all() and (transmissivity <= 1.0).all()
    np.testing.assert_array_equal(transmissivity[vegsh == 1], 1.0)
    assert (transmissivity[(vegsh == 0) & (path > 0)] < 1.0).all()
    assert (path >= 0.0).all() and path.max() > 0.0


def test_zero_leaf_area_density_is_transparent():
    scene = _city_scene()
    lut = {1: {"LAD": 0.0}, 2: {"LAD": 0.0}}
    *_, transmissivity, path = _treecover_np(scene, 200, 55, lut=lut)

    np.testing.assert_array_equal(transmissivity, 1.0)
    assert path.max() > 0.0


def test_non_positive_ids_are_no_tree():
    scene = _city_scene()
    scene["treecover"] = np.where(scene["treecover"] > 0, -9999, 0)
    *_, transmissivity, path = _treecover_np(scene, 200, 55, lut={})

    np.testing.assert_array_equal(transmissivity, 1.0)
    np.testing.assert_array_equal(path, 0.0)


@pytest.mark.parametrize("azimuth,altitude", [(180, 30), (247, 62)])
def test_bush_crown_base_is_not_below_ground(azimuth, altitude):
    """Trunk zone 0: the crown starts at the ground, not below it."""
    top = 4.0
    scene = _slab_scene(base=0.0, top=top)
    *_, path = _treecover_np(scene, azimuth, altitude, lut={1: {"LAD": 1.0}})

    inner = _interior(scene["a"].shape[0], top, altitude, 1.0)
    np.testing.assert_allclose(
        path[inner], top / np.sin(np.deg2rad(altitude)), rtol=1e-9
    )


def test_invalid_inputs_raise():
    scene = _city_scene()
    with pytest.raises(ValueError, match="not in treecover_lut"):
        _treecover_np(scene, 200, 55, lut={1: {"LAD": 1.0}})
    with pytest.raises(ValueError, match="treecover_lut must be provided"):
        _treecover_np(scene, 200, 55, lut=None)
    with pytest.raises(ValueError, match="LAD >= 0"):
        _treecover_np(scene, 200, 55, lut={1: {"LAD": -1.0}, 2: {"LAD": 1.0}})
    with pytest.raises(ValueError, match="altitude"):
        _treecover_np(scene, 200, 0)
    scene["treecover"] = scene["treecover"][:-1, :]
    with pytest.raises(ValueError, match="shape"):
        _treecover_np(scene, 200, 55)


# ---------------------------------------------------------------------------
# torch
# ---------------------------------------------------------------------------
def _devices():
    if not HAS_TORCH:
        return []
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        devices.append("xpu")
    return devices


requires_torch = pytest.mark.skipif(
    not HAS_TORCH, reason="torch not installed"
)
torch_cases = pytest.mark.parametrize(
    "device_name,dtype_name",
    [(dev, dt) for dev in _devices() for dt in ("float64", "float32")],
)


def _run_torch(
    scene, azimuth, altitude, device, dtype, wall_scheme=False, baseline=False
):
    def grid(name):
        return torch.tensor(scene[name], dtype=dtype, device=device)

    args = [
        grid("a"),
        grid("vegdem"),
        grid("vegdem2"),
        torch.tensor(float(azimuth), dtype=torch.float64, device=device),
        torch.tensor(float(altitude), dtype=torch.float64, device=device),
        torch.tensor(1.0, device=device),
        torch.tensor(scene["amaxvalue"], device=device),
        grid("bush"),
        grid("walls"),
        grid("aspect"),
        device,
    ]
    if wall_scheme:
        args += [grid("walls"), grid("aspect")]
    if baseline:
        return shadow_torch.shadowingfunction_wallheight_23(*args)
    return args


@requires_torch
@torch_cases
@pytest.mark.parametrize("azimuth,altitude", ANGLES + OVERHEAD)
def test_torch_matches_numpy(device_name, dtype_name, azimuth, altitude):
    device = torch.device(device_name)
    dtype = getattr(torch, dtype_name)
    scene = _city_scene()

    expected = _treecover_np(scene, azimuth, altitude)
    args = _run_torch(scene, azimuth, altitude, device, dtype)
    result = shadow_torch.shadowingfunction_wallheight_23_treecover(
        *args,
        treecover=torch.tensor(scene["treecover"], device=device),
        treecover_lut=LUT,
    )

    assert len(result) == len(expected) == 10
    vegsh, sh, *_, transmissivity, path = result
    assert transmissivity.dtype == dtype and path.dtype == dtype
    np.testing.assert_array_equal(vegsh.cpu().numpy(), expected[0])
    np.testing.assert_array_equal(sh.cpu().numpy(), expected[1])
    np.testing.assert_allclose(
        transmissivity.cpu().numpy(), expected[8], atol=1e-4
    )
    np.testing.assert_allclose(path.cpu().numpy(), expected[9], atol=1e-3)


@requires_torch
@torch_cases
@pytest.mark.parametrize("azimuth,altitude", [(200, 55), (90, 20), (0, 90)])
@pytest.mark.parametrize("wall_scheme", [False, True])
def test_torch_shadow_outputs_identical_to_baseline(
    device_name, dtype_name, azimuth, altitude, wall_scheme
):
    if wall_scheme and dtype_name == "float32":
        pytest.skip("shadowingfunction_wallheight_23 needs float64 grids here")
    device = torch.device(device_name)
    dtype = getattr(torch, dtype_name)
    scene = _city_scene()

    expected = _run_torch(
        scene, azimuth, altitude, device, dtype, wall_scheme, baseline=True
    )
    args = _run_torch(scene, azimuth, altitude, device, dtype, wall_scheme)
    without = shadow_torch.shadowingfunction_wallheight_23_treecover(*args)
    args = _run_torch(scene, azimuth, altitude, device, dtype, wall_scheme)
    azimuth_in, altitude_in = args[3].clone(), args[4].clone()
    result = shadow_torch.shadowingfunction_wallheight_23_treecover(
        *args, treecover=scene["treecover"], treecover_lut=LUT
    )

    # the sun position tensors are not changed in place
    assert torch.equal(args[3], azimuth_in) and torch.equal(
        args[4], altitude_in
    )
    assert len(without) == len(expected) == (9 if wall_scheme else 8)
    assert len(result) == len(expected) + 2
    for res, wout, exp in zip(result, without, expected):
        assert torch.equal(res, exp)
        assert torch.equal(wout, exp)


@requires_torch
@torch_cases
def test_torch_debug_output_and_python_float_angles(device_name, dtype_name):
    device = torch.device(device_name)
    dtype = getattr(torch, dtype_name)
    scene = _city_scene()

    args = _run_torch(scene, 200, 55, device, dtype)
    args[3], args[4] = 200.0, 55.0  # plain Python floats are accepted
    *_, transmissivity, path, per_tree = (
        shadow_torch.shadowingfunction_wallheight_23_treecover(
            *args, treecover=scene["treecover"], treecover_lut=LUT, debug=True
        )
    )
    *_, expected_t, expected_path, expected_per_tree = (
        shadow_np.shadowingfunction_wallheight_23_treecover(
            *_run_np(scene, 200, 55)[0],
            treecover=scene["treecover"],
            treecover_lut=LUT,
            debug=True,
        )
    )

    assert sorted(per_tree) == [1, 2]
    np.testing.assert_allclose(
        transmissivity.cpu().numpy(), expected_t, atol=1e-4
    )
    np.testing.assert_allclose(path.cpu().numpy(), expected_path, atol=1e-3)
    for tree_id in (1, 2):
        np.testing.assert_allclose(
            per_tree[tree_id].cpu().numpy(),
            expected_per_tree[tree_id],
            atol=1e-3,
        )


@requires_torch
def test_torch_invalid_inputs_raise():
    device = torch.device("cpu")
    scene = _city_scene()

    def run(azimuth=200, altitude=55, **kwargs):
        args = _run_torch(scene, azimuth, altitude, device, torch.float64)
        return shadow_torch.shadowingfunction_wallheight_23_treecover(
            *args, **kwargs
        )

    with pytest.raises(ValueError, match="not in treecover_lut"):
        run(treecover=scene["treecover"], treecover_lut={1: {"LAD": 1.0}})
    with pytest.raises(ValueError, match="treecover_lut must be provided"):
        run(treecover=scene["treecover"])
    with pytest.raises(ValueError, match="altitude"):
        run(altitude=0, treecover=scene["treecover"], treecover_lut=LUT)
    with pytest.raises(ValueError, match="shape"):
        run(treecover=scene["treecover"][:-1, :], treecover_lut=LUT)
