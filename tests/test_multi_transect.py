import json
from datetime import datetime

import numpy as np
import pytest
import xarray as xr

import pyorc
from pyorc import models

Z_LOWEST = 1182.2  # elevation of the lowest bed point, equal to z_0 with h_ref = 0, so h_a is height above it
IMAGE_SHAPE = (1080, 1920)
LOG_SHORE_PARAMS = {"k_st": 30.0, "S0": 0.0015, "dist_scale": 1.5, "alpha": 1.5, "pw": 0.1}
# water levels are chosen so that there are a lot with a small depth, and only a few with high depths
WATER_LEVELS = [0.02, 0.03, 0.05, 0.07, 0.09, 0.13, 0.18, 0.5, 1.0, 2.0]
XCOORDS = np.zeros(11)
YCOORDS = np.arange(11, dtype=float)
# create a logical shape for bed elevation
ZCOORDS = Z_LOWEST + 0.01 * (YCOORDS - 5) ** 2 + 0.005 * (YCOORDS - 5) ** 4


def _make_camera_config():
    """Create a camera looking upstream at the cross-section, placed in the local coordinate system of the transects."""
    camera_matrix = np.array([[1550.0, 0.0, 960.0], [0.0, 1550.0, 540.0], [0.0, 0.0, 1.0]])
    lens = np.array([20.0, 5.0, Z_LOWEST + 8.0])
    target = np.array([0.0, 5.0, Z_LOWEST])
    forward = (target - lens) / np.linalg.norm(target - lens)
    right = np.array([0.0, 1.0, 0.0])
    down = np.cross(forward, right)
    ground_xy = np.array([[-3.0, -2.0], [3.0, -2.0], [3.0, 12.0], [-3.0, 12.0]])
    rel = np.c_[ground_xy, np.full(len(ground_xy), Z_LOWEST)] - lens
    cam_z = rel @ forward
    src = np.c_[
        camera_matrix[0, 0] * (rel @ right) / cam_z + camera_matrix[0, 2],
        camera_matrix[1, 1] * (rel @ down) / cam_z + camera_matrix[1, 2],
    ]
    # cam config was assumed measured during no flow conditions (h_ref = 0.0)
    return pyorc.CameraConfig(
        height=IMAGE_SHAPE[0],
        width=IMAGE_SHAPE[1],
        gcps={"src": src.tolist(), "dst": ground_xy.tolist(), "h_ref": 0.0, "z_0": Z_LOWEST},
        lens_position=lens.tolist(),
        camera_matrix=camera_matrix,
        dist_coeffs=np.zeros((4, 1)),
        window_size=64,
        resolution=0.01,
    )


@pytest.fixture()
def transects():
    cam = _make_camera_config()
    rng = np.random.default_rng(0)
    transects = []
    for h_a in WATER_LEVELS:
        depth = np.maximum(cam.h_to_z(h_a) - ZCOORDS, 0.0)
        wet = depth > 0
        # distance to the nearest dry point, which acts as shore
        dist = np.abs(YCOORDS[:, None] - YCOORDS[~wet][None, :]).min(axis=1)
        v = models.log_shore((depth, dist), **LOG_SHORE_PARAMS) * rng.normal(1.0, 0.01, YCOORDS.size)
        v[~wet] = np.nan
        # simulate some wetted points lacking a valid velocity measurement
        v[wet & (rng.random(YCOORDS.size) < 0.1)] = np.nan
        transects.append(
            xr.Dataset(
                data_vars={"v_eff_nofill": (("quantile", "points"), v[None, :])},
                coords={
                    "quantile": [0.5],
                    "xcoords": ("points", XCOORDS),
                    "ycoords": ("points", YCOORDS),
                    "zcoords": ("points", ZCOORDS),
                },
                attrs={
                    "h_a": json.dumps(h_a),
                    "camera_config": cam.to_json(),
                    "camera_shape": str(list(IMAGE_SHAPE)),
                },
            )
        )
    return transects


@pytest.fixture()
def multi_transect(transects):
    return pyorc.MultiTransect.from_transects(
        transects, time_coords=[datetime(2000, 1, 1, i, 0, 0) for i in range(len(transects))]
    )


@pytest.fixture()
def multi_transect_time_reversed(transects):
    # used to test if the sorting method works
    return pyorc.MultiTransect.from_transects(
        transects, time_coords=[datetime(2000, 1, 1, i, 0, 0) for i in reversed(range(len(transects)))]
    )


def test_water_level_distribution(multi_transect):
    h_a = multi_transect.multi_transect.h_a.values
    assert len(h_a) == 10
    assert len(np.unique(h_a)) == len(h_a)
    assert np.sum((h_a > 0) & (h_a < 0.1)) == 5
    assert np.sum((h_a >= 0.1) & (h_a < 0.2)) == 2
    assert np.sum(h_a >= 0.2) == 3


def test_sel_subset_quantile_range(multi_transect):
    mt = multi_transect.multi_transect
    subset = mt.sel_quantile_range(q_min=0.1, q_max=0.8)
    h_a = mt.h_a.values
    mask = (h_a >= h_a[1]) & (h_a <= h_a[7])
    assert np.all(subset.multi_transect.h_a.values == h_a[mask])


def test_depths_match_water_levels_at_lowest_point(multi_transect):
    mt = multi_transect.multi_transect
    # the lowest bed point is at the centre of the cross-section (ycoords == 5)
    assert np.allclose(mt.depths.isel(points=5).values, mt.h_a.values)


def test_camera_config_projects_cross_section_into_image(multi_transect):
    cam = multi_transect.multi_transect.camera_config
    projected = cam.project_points(np.c_[XCOORDS, YCOORDS, ZCOORDS], within_image=True)
    assert np.isfinite(projected).all()
    assert np.all((projected[:, 0] >= 0) & (projected[:, 0] < IMAGE_SHAPE[1]))
    assert np.all((projected[:, 1] >= 0) & (projected[:, 1] < IMAGE_SHAPE[0]))


def test_measured_velocities_contain_missing_values(multi_transect):
    mt = multi_transect.multi_transect
    v = mt.measured_velocities.values
    dry = mt.depths.values <= 0
    assert np.isnan(v[dry]).all()
    assert np.isnan(v[~dry]).any()
    assert np.isfinite(v[~dry]).any()


def test_multi_transect_time_sorting(multi_transect_time_reversed):
    times = multi_transect_time_reversed["time"].values
    h_a = multi_transect_time_reversed["water_level"].values
    assert np.all(times[:-1] <= times[1:])
    # water levels should be in the exact reverse order
    assert np.all(h_a[:-1] >= h_a[1:])


def test_measured_velocities_follow_log_shore(multi_transect):
    mt = multi_transect.multi_transect
    expected = mt.model_apply("log_shore", **LOG_SHORE_PARAMS)
    v = mt.measured_velocities.values
    valid = np.isfinite(v)
    rel_err = np.abs(v[valid] - expected[valid]) / expected[valid]
    assert np.all(rel_err < 0.25)
    assert np.median(rel_err) < 0.05


def test_single_time_stamp(multi_transect):
    mt = multi_transect.isel(time=1).multi_transect
    expected = mt.model_apply("log_shore", **LOG_SHORE_PARAMS)
    v = mt.measured_velocities.values
    valid = np.isfinite(v)
    rel_err = np.abs(v[valid] - expected[valid]) / expected[valid]
    assert np.all(rel_err < 0.25)
    assert np.median(rel_err) < 0.05


def test_fit_model(multi_transect):
    mt = multi_transect.multi_transect
    fitted_params, _ = mt.model_fit(
        model_name="log_shore",
        weights=1.0,
    )
    assert isinstance(fitted_params, dict)
    for key in LOG_SHORE_PARAMS:
        assert key in fitted_params


def test_model_fit_with_fixed_parameter(multi_transect):
    mt = multi_transect.multi_transect
    params, result = mt.model_fit(
        model_name="log_shore", fix_params={"S0": 0.0015, "alpha": 1.5}, seed=0, maxiter=20, polish=False
    )
    assert params["S0"] == 0.0015
    assert set(params) == set(LOG_SHORE_PARAMS)
    assert result.x.size == 3  # as we fix 2 / 5 parameters, only 3 should be free and shown in optimization result


@pytest.mark.parametrize("per_sample", [False, True])
def test_h_a_weights_sum_to_one_per_class(multi_transect, per_sample):
    mt = multi_transect.multi_transect
    weights = mt.get_weights(per_sample=per_sample, dx=5)  # we set dx to 5 because we have only 10 samples
    h_a = mt.h_a.values
    # any higher class value should have higher weight
    assert np.all(weights.values[h_a < 0.1] < (weights.values[h_a >= 0.1]).min())
    assert weights.values.max() in weights.values[h_a > 0.4]  # highest weight should be in the highest class
    assert np.isclose(weights.sum(), 1.0)


@pytest.mark.parametrize(("per_sample", "ndim"), [(False, 0), (True, 1)])
def test_rmse(multi_transect, per_sample, ndim):
    mt = multi_transect.multi_transect
    expected = mt.model_apply("log_shore", **LOG_SHORE_PARAMS)
    # store these in a new variable
    mt._obj["v_model"] = (("time", "points"), expected)
    # evaluate rmse
    rmse = mt.rmse("v_eff_nofill", "v_model", per_sample=per_sample)
    bias = mt.bias("v_eff_nofill", "v_model", per_sample=per_sample)
    assert rmse.ndim == ndim
    assert bias.ndim == ndim
