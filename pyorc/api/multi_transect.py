"""Multi-transect module for pyorc."""

from typing import Dict, List

import numpy as np
import pandas as pd
import xarray as xr

from pyorc import models
from pyorc.api.orcbase import ORCBase


@xr.register_dataset_accessor("multi_transect")
class MultiTransect(ORCBase):
    """Transect functionalities that can be applied on ``xarray.Dataset``."""

    def __init__(self, xarray_obj):
        """Initialize a multi-transect ``xarray.Dataset`` containing velocities in ``[points, videos]`` dimensions.

        Parameters
        ----------
        xarray_obj: xr.Dataset
            multi-transect data fields (from ``pyorc.MultiTransect.from_transects``)

        """
        super(MultiTransect, self).__init__(xarray_obj)

    @classmethod
    def from_transects(cls, transects, dim="videos", dim_coords=None, quantile=0.5):
        """Create a multi-transect by concatenating transects along videos.

        Parameters
        ----------
        transects : list of Transect
            list of transect objects to concatenate along the videos dimension
        dim : str, optional
            name of the dimension along which to concatenate the transects (default: "videos")
        dim_coords : list, optional
            coordinates for the concatenation dimension (default: None)
        quantile : float, optional
            quantile to use for water level aggregation (default: 0.5)

        Examples
        --------
        Create a ``MultiTransect`` from existing ``Transect`` objects:

        >>> multi_transect = MultiTransect.from_transects(
        ...     [transect_1, transect_2], dim_coords=["video_1", "video_2"]
        ... )

        If ``dim_coords`` is not provided, the videos dimension will be indexed by integers starting from 0.

        """
        # check that the coordinates are identical in all transects
        for name in ["xcoords", "ycoords", "zcoords"]:
            reference = transects[0][name]
            for transect in transects[1:]:
                if name not in transect or not np.array_equal(reference.values, transect[name].values, equal_nan=True):
                    raise ValueError(
                        f"Variable '{name}' must be identical in all transects to be combined in a multi-transect"
                    )
        # extract water level from each transect
        h = [transect.transect.h_a for transect in transects]
        if dim_coords is not None:
            if len(dim_coords) != len(transects):
                raise ValueError("Length of dim_coords must match the number of transects")
            dim_index = pd.Index(dim_coords, name=dim)
        else:
            dim_index = dim  # range of ints used and also re-created with further concats
        if quantile is None:
            multi_transect = xr.concat(
                [transect for transect in transects], dim=dim_index
            )  # keep all quantiles if quantile is None
        else:
            multi_transect = xr.concat([transect.sel(quantile=quantile) for transect in transects], dim=dim_index)
        # add the water levels
        multi_transect["water_level"] = ("videos", h)
        multi_transect["water_level"].attrs.update(
            {
                "units": "m",
                "standard_name": "water_surface_height_above_reference_datum",
            }
        )
        return multi_transect

    @property
    def water_levels(self):
        """Return the water levels for each video in the multi-transect."""
        return self._obj["water_level"]

    @property
    def h_a(self):
        """Override the original h_a definition. Actual water level belonging to the processed video."""
        return self.water_levels

    @property
    def z_levels(self):
        """Return the water level in the xyz coordinate system of the camera configuration."""
        return self.camera_config.h_to_z(self.water_levels)

    @property
    def depths(self):
        """Return the depth for each point and video in the multi-transect."""
        return np.maximum(self.z_levels - self._obj["zcoords"], 0)

    @property
    def measured_velocities(self):
        """Return the measured velocities for each point and video in the multi-transect."""
        return self._obj["v_eff_nofill"]

    @property
    def distance_to_shore(self):
        """Return the distance to the nearest point with non-positive depth.

        Distances use the units of ``xcoords`` and ``ycoords``. Transects
        without a valid shore point have NaN distances.
        """

        def nearest_shore(depth, x, y):
            """Compute the distance to the nearest shore point for each point with a depth."""
            valid = np.isfinite(x) & np.isfinite(y)
            shore = (depth <= 0) & valid
            result = np.full(depth.shape, np.nan, dtype=float)
            if np.any(shore):
                result[valid] = np.hypot(x[valid, None] - x[shore], y[valid, None] - y[shore]).min(axis=1)
            return result

        depths = self.depths
        return xr.apply_ufunc(
            nearest_shore,
            depths,
            self._obj["xcoords"],
            self._obj["ycoords"],
            input_core_dims=[["points"], ["points"], ["points"]],
            output_core_dims=[["points"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
            dask_gufunc_kwargs={"allow_rechunk": True},
        ).transpose(*depths.dims)

    def weights_classes(self, interval: float = 0.1, per_sample: bool = False) -> xr.DataArray:
        """Derive per-transect, or per-sample weights that balance water level classes.

        Transects are grouped into classes of width `interval` [m] counted from the lowest `h_a`. Each class receives
        a total weight of 1, shared equally by its transects, so every transect in a class of size n gets 1 / n.

        Parameters
        ----------
        interval : float, optional
            Width of the water level classes in meters, by default 0.1.
        per_sample : bool, optional
            If True, return weights per sample (point) instead of per transect, by default False.

        Returns
        -------
        xr.DataArray
            Weight per video, or per sample if `per_sample` is True, with the same coordinates as `h_a`.

        """
        if interval <= 0:
            raise ValueError("interval must be positive")
        h_a = self.h_a
        # round before flooring to avoid float artefacts at class boundaries
        classes = np.floor(np.round((h_a.values - h_a.values.min()) / interval, 9)).astype(int)
        _, inverse, counts = np.unique(classes, return_inverse=True, return_counts=True)
        weights = 1.0 / counts[inverse]
        if per_sample:
            weights = weights[:, None] * np.ones((1, self._obj["xcoords"].size))
            return xr.DataArray(
                weights,
                dims=("video", "points"),
                coords={"video": h_a.coords["video"], "points": self._obj["xcoords"]},
                name="weights",
            )
        return xr.DataArray(weights, dims=h_a.dims, coords=h_a.coords, name="weights")

    def model_fit(
        self,
        model_name: str,
        weights: float | List[float] = 1.0,
        bounds: Dict[str, tuple[float, float]] | None = None,
        initial: Dict[str, float] | None = None,
        fix_params: Dict[str, float] | None = None,
        **options,
    ):
        """Fit a registered model; weights must be a scalar or xarray.DataArray.

        Parameters listed in `fix_params` are kept at the given value and are not optimized. The returned dictionary
        contains all model parameters, fixed and fitted, and the second return value is the optimizer result, whose
        `x` only holds the fitted (free) parameters.
        """
        from scipy.optimize import differential_evolution

        try:
            spec = models.MODEL_SPECS[model_name]
        except KeyError as exc:
            raise ValueError(f"Unknown hydraulic model: {model_name!r}") from exc

        # select model
        model_func = getattr(models, model_name)

        parameter_bounds = spec["bounds"].copy()
        # handling of specified parameter bounds
        if bounds is not None:
            unknown = bounds.keys() - parameter_bounds.keys()
            if unknown:
                raise ValueError(f"Unknown parameters for model {model_name!r}: {sorted(unknown)}")
            parameter_bounds.update(bounds)

        # retrieve search bounds
        names = tuple(parameter_bounds)
        bounds_array = np.asarray(list(parameter_bounds.values()), dtype=float)
        if bounds_array.shape != (len(names), 2) or not np.isfinite(bounds_array).all():
            raise ValueError("Bounds must contain finite (lower, upper) pairs")
        lower_all, upper_all = bounds_array.T
        if np.any(upper_all - lower_all <= 0):
            raise ValueError("Each upper bound must be greater than its lower bound")

        # handling of fixed parameters, these are excluded from the optimization
        fix_params = {} if fix_params is None else fix_params
        unknown = fix_params.keys() - parameter_bounds.keys()
        if unknown:
            raise ValueError(f"Unknown parameters for model {model_name!r}: {sorted(unknown)}")
        if not all(np.isfinite(value) for value in fix_params.values()):
            raise ValueError("Fixed parameter values must be finite")
        # create boolean index for free parameters within full list of parameter names
        free = np.asarray([name not in fix_params for name in names])
        if not free.any():
            raise ValueError("At least one parameter must be free to be optimized")
        # values of all parameters, fixed ones are final, free ones are placeholders
        template = np.asarray([fix_params.get(name, np.nan) for name in names], dtype=float)
        # get the span and lower bounds for only the free parameters
        lower, span = lower_all[free], (upper_all - lower_all)[free]
        free_names = tuple(name for name, is_free in zip(names, free) if is_free)

        # retrieve initial parameters
        initial = spec["initial"] if initial is None else initial
        if initial is not None:
            if unknown_initial := set(initial) - set(names):
                raise ValueError(f"Initial values for unknown parameters: {sorted(unknown_initial)}")
            if missing_initial := set(free_names) - set(initial):
                raise ValueError(f"Initial values must specify every free parameter: {sorted(missing_initial)}")
            # create x0 in precise sorted order, only for free parameters
            x0 = np.asarray([initial[name] for name in free_names], dtype=float)
            if not np.isfinite(x0).all() or np.any((x0 < lower) | (x0 > lower + span)):
                raise ValueError("Initial values must be finite and within bounds")
            options["x0"] = (x0 - lower) / span

        # get all input/output values in flattened form
        inputs = [getattr(self, name).values.flatten() for name in spec["inputs"]]
        output = getattr(self, spec["output"]).values.flatten()
        if isinstance(weights, xr.DataArray):
            # broadcast per-video weights to the shape of the output, flattened in the same order
            output_da = getattr(self, spec["output"])
            weights = weights.broadcast_like(output_da).transpose(*output_da.dims).values.flatten()
        elif not isinstance(weights, (np.ndarray, list)):
            if np.ndim(weights) != 0:
                raise ValueError("weights must be a scalar, list or numpy array")
            weights = np.ones_like(np.array(output), dtype=np.float64) * weights
        else:
            weights = np.atleast_1d(weights)
        if np.any(np.atleast_1d(weights) < 0):
            raise ValueError("Weights must be non-negative")
        # add the weights, ensuring this also works with scalars
        values = np.array(inputs + [output] + [weights])
        # arrays = xr.broadcast(*xr.align(*arrays, join="exact"))
        # values = [np.asarray(array.values).ravel() for array in arrays]
        # *inputs, target, weights_array = values
        valid = np.all(np.isfinite(values), axis=0)
        valid &= weights > 0
        valid &= np.abs(output) > 0  # absolute value of target must be a quantity

        if not valid.any():
            raise ValueError("No finite observations with positive weights")

        *inputs, output, weights_array = values[:, valid]  # TODO test if transform is needed or not

        x = tuple(value for value in inputs)
        y = output
        w = weights_array

        result = differential_evolution(
            models.wrap_mse_fixed,
            bounds=[(0.0, 1.0)] * len(free_names),
            args=(model_func, x, y, w, lower, span, template, free),
            **options,
        )
        result.x = lower + result.x * span
        params = dict(zip(names, template))
        params.update(zip(free_names, result.x))
        return params, result

    def model_apply(self, model_name, **params):
        """Apply the specified model to the transect data.

        Parameters
        ----------
        model_name : str
            Name of the model to apply.
        **params : dict
            Model parameters with values.

        Returns
        -------
        np.ndarray
            Model predictions for the transect data, following the same shape as the inputs

        """
        spec = models.MODEL_SPECS[model_name]
        model_func = getattr(models, model_name)
        # collect the inputs
        # get all input/output values in flattened form
        inputs = (getattr(self, name).values for name in spec["inputs"])

        # full_params = [params[name] for name in spec["inputs"]]
        return model_func(inputs, **params)
