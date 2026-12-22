import json

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

import pyorc

try:
    # Try to import cartopy
    import cartopy  # noqa: F401

    CARTOPY_AVAILABLE = True
except ImportError:
    CARTOPY_AVAILABLE = False


@pytest.mark.parametrize(("distance", "nr_points"), [(None, 36), (0.1, 50), (0.3, 17)])
def test_get_transect(piv, cross_section, distance, nr_points):
    x, y, z = (cross_section["x"], cross_section["y"], cross_section["z"])
    ds_points = piv.velocimetry.get_transect(x, y, z, crs=32735, rolling=4, distance=distance)
    # check if the angle is computed correctly
    assert np.isclose(ds_points["v_dir"][0].values, -4.41938864)
    assert (len(ds_points.points)) == nr_points


@pytest.mark.parametrize("mode", ["local", "camera", "geographical"])
@pytest.mark.parametrize(
    "method",
    [
        "quiver",
        "pcolormesh",
        "scatter",
        "streamplot",
    ],
)
def test_plot(piv, mode, method):
    if mode == "geographical" and not CARTOPY_AVAILABLE:
        pytest.importorskip("cartopy", "Cartopy is required for geographical plotting")
    plot = True
    if method == "streamplot":
        if mode != "local":
            # skipping the test, because streamplot only works local
            plot = False
    if plot:
        piv.mean(dim="time", keep_attrs=True).velocimetry.plot(method=method, mode=mode, add_colorbar=True)
    plt.close("all")


def test_to_ugrid(piv, tmp_path):
    fn = tmp_path / "velocimetry_ugrid.nc"
    ds_ugrid = piv.velocimetry.to_ugrid()
    ds_ugrid.to_netcdf(fn)
    assert fn.exists()


@pytest.mark.parametrize(
    ("camera_shape", "exc", "match"),
    [
        ("__import__('os').system('id') or [720, 1280]", json.JSONDecodeError, "Expecting"),  # not JSON
        ("[720]", ValueError, "must be a list of two integers"),  # too few values
        ("[720, 1280, 3]", ValueError, "must be a list of two integers"),  # too many values
        ('"720x1280"', ValueError, "must be a list of two integers"),  # not a list
    ],
)
def test_camera_shape_invalid_raises(camera_shape, exc, match):
    cc = pyorc.CameraConfig(height=720, width=1280)
    ds = xr.Dataset(attrs={"camera_shape": camera_shape, "camera_config": cc.to_json(), "h_a": "0.0"})
    with pytest.raises(exc, match=match):
        _ = ds.velocimetry.camera_config
