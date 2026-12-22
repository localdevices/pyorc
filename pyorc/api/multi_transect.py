"""Multi-transect module for pyorc."""

from typing import Dict, List

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import differential_evolution
from tqdm import tqdm

from pyorc import models
from pyorc.api.orcbase import ORCBase
from pyorc.helpers import linear_derivative

# list of variables that should be excluded in time concatenation
STATIC_VARIABLES = ["xp", "yp", "xs", "ys", "x", "y", "xcoords", "ycoords", "zcoords", "cols", "rows"]


@xr.register_dataset_accessor("multi_transect")
class MultiTransect(ORCBase):
    """Transect functionalities that can be applied on ``xarray.Dataset``."""

    def __init__(self, xarray_obj):
        """Initialize a multi-transect ``xarray.Dataset`` containing velocities in ``[points, time]`` dimensions.

        Parameters
        ----------
        xarray_obj: xr.Dataset
            multi-transect data fields (from ``pyorc.MultiTransect.from_transects``)

        """
        super(MultiTransect, self).__init__(xarray_obj)

    @classmethod
    def from_transects(cls, transects, time_coords=None, quantile=0.5, progress=False):
        """Create a multi-transect by concatenating transects along videos from different times with same camera config.

        Parameters
        ----------
        transects : list of Transect
            list of transect objects to concatenate along the time dimension
        time_coords : list, optional
            coordinates for the concatenation time dimension (default: None)
        quantile : float, optional
            quantile to use for water level aggregation (default: 0.5)
        progress : bool, optional
            whether to display a progress bar during processing (default: False)

        Examples
        --------
        Create a ``MultiTransect`` from two existing ``Transect`` objects:

        >>> multi_transect = MultiTransect.from_transects(
        ...     [transect_1, transect_2],
                time_coords=[
                    datetime(2000, 1, 1, 12, 0, 0),
                    datetime(2000, 1, 1, 13, 0, 0)
                ]
        ... )

        If ``time_coords`` is not provided, the time dimension will be indexed by integers starting from 0.

        """
        dim_index = "time"  # fixed concatenation dimension
        # check that the coordinates are identical in all transects
        for name in ["xcoords", "ycoords", "zcoords"]:
            reference = transects[0][name]
            for transect in transects[1:]:
                if name not in transect or not np.array_equal(reference.values, transect[name].values, equal_nan=True):
                    raise ValueError(
                        f"Variable '{name}' must be identical in all transects to be combined in a multi-transect"
                    )
        if time_coords is not None:
            if len(time_coords) != len(transects):
                raise ValueError("Length of time_coords must match the number of transects")
            dim_index = pd.Index(time_coords, name="time")
            # sort over the dim_index
            transects = [transect for _, transect in sorted(zip(dim_index, transects), key=lambda x: x[0])]
            # also sort time
            dim_index = pd.Index(sorted(dim_index), name="time")

        # extract water level from each (sorted) transect
        h = [transect.transect.h_a for transect in transects]
        # also remove h_a as attribute from each transect to avoid duplication
        for transect in transects:
            if "h_a" in transect.attrs:
                del transect.attrs["h_a"]

        if progress:
            transect_queue = list(tqdm(transects, desc="Processing transects"))
        else:
            transect_queue = transects
        # prepare time dimension in each time-variable. This is much faster than letting xr.concat orchestrate this.
        transects = [
            t.assign({v: lambda t, v=v: t[v].expand_dims("time") for v in t.data_vars if v not in STATIC_VARIABLES})
            for t in transect_queue
        ]
        if quantile is not None:
            transects = [transect.sel(quantile=quantile) for transect in transects]
        multi_transect = xr.concat(
            transects,
            dim=dim_index,
            data_vars="minimal",  # Only concat variables that include the concat dim
            coords="minimal",  # Only concat coordinates that include the concat dim
            compat="override",  # Trust the first dataset's attributes/static vars without comparing
            join="override",
        )  # keep all quantiles if quantile is None

        # add the water levels
        multi_transect["water_level"] = ("time", h)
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

    def sel_quantile_range(self, q_min: float = 0.0, q_max: float = 1.0) -> xr.Dataset:
        """Select a subset of the MultiTransect instance based on the quantile range of water levels."""
        h_a = self.h_a.values
        h_low = np.quantile(h_a, q_min)
        h_high = np.quantile(h_a, q_max)
        mask = (h_a >= h_low) & (h_a <= h_high)
        return self._obj.isel(time=mask)

    def get_weights(self, dx: int = 100, per_sample: bool = False) -> xr.DataArray:
        """Derive per-transect, or per-sample weights using local derivative as a weight measure.

        The derivative of the CDF of water levels is used to determine a weight for each transect. The local derivative
         is calculated using a maximum amount of samples

        Parameters
        ----------
        dx : int, optional
            Maximum number of samples used to calculate the local derivative, by default 100.
        per_sample : bool, optional
            If True, return weights per sample (point) instead of per transect, by default False.

        Returns
        -------
        xr.DataArray
            Weight per video, or per sample if `per_sample` is True, with the same coordinates as `h_a`.

        """
        if dx <= 3:
            raise ValueError(f"dx must be positive and at least 4 samples, now set to {dx}")
        h_a = self.h_a
        cdf = np.linspace(0, 1, len(h_a))
        # get the sorted indices of h_a
        h_a_index = np.argsort(h_a.values)

        dy_dx = linear_derivative(h_a.values[h_a_index], cdf, dx)

        weights = np.zeros(len(h_a))
        weights[h_a_index] = 1.0 / dy_dx[:]
        weights = weights / weights.sum()

        if per_sample:
            weights = weights[:, None] * np.ones((1, self._obj["points"].size))
            return xr.DataArray(
                weights / weights.sum(),  # ensure all weights sum to 1
                dims=("time", "points"),
                coords={"time": h_a.coords["time"], "points": self._obj["points"]},
                name="weights",
            )
        return xr.DataArray(weights / weights.sum(), dims=h_a.dims, coords=h_a.coords, name="weights")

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
            # updating="deferred",
            # seed=0,
            # popsize=10,
            # workers=4,
            # init="latinhypercube",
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

    def rmse(self, var_name_1, var_name_2, per_sample=False, fraction=True):
        """Compute the root mean square error between two variables.

        Parameters
        ----------
        var_name_1 : str
            Name of the first variable.
        var_name_2 : str
            Name of the second variable.
        per_sample : bool, optional
            If True, compute RMSE per sample, otherwise compute overall RMSE.
        fraction : bool, optional
            If True, normalize the error by the second variable.

        Returns
        -------
        float or np.ndarray
            RMSE value(s).

        """
        v1 = getattr(self._obj, var_name_1).values
        v2 = getattr(self._obj, var_name_2).values
        if per_sample:
            axis = 1
        else:
            axis = None
        if fraction:
            # return per transect
            return np.sqrt(np.nanmean((v1 - v2) ** 2, axis=axis)) / np.nanmean(np.abs(v2), axis=axis)
        return np.sqrt(np.nanmean((v1 - v2) ** 2, axis=axis))

    def bias(self, var_name_1, var_name_2, per_sample=False, fraction=True):
        """Compute the bias between two variables.

        Parameters
        ----------
        var_name_1 : str
            Name of the first variable.
        var_name_2 : str
            Name of the second variable.
        per_sample : bool, optional
            If True, compute bias per sample, otherwise compute overall bias.
        fraction : bool, optional
            If True, return the bias as a fraction of the second variable.

        Returns
        -------
        float or np.ndarray
            Bias value(s).

        """
        v1 = getattr(self._obj, var_name_1).values
        v2 = getattr(self._obj, var_name_2).values
        if per_sample:
            axis = 1
        else:
            axis = None
        if fraction:
            return np.nanmean(v1 - v2, axis=axis) / np.nanmean(np.abs(v2), axis=axis)
        return np.nanmean(v1 - v2, axis=axis)
