"""pyorc: free and open-source image-based surface velocity and discharge."""

__version__ = "0.9.11dev"

# do not change the order of imports to prevent circular imports
from .api import CameraConfig, CrossSection, Frames, Transect, MultiTransect, Velocimetry, Video  # noqa
from .api import get_camera_config, load_camera_config  # noqa
from . import cli, sample_data, service  # noqa

from .project import *  # noqa

__all__ = [
    "CameraConfig",
    "load_camera_config",
    "get_camera_config",
    "Video",
    "Frames",
    "Velocimetry",
    "Transect",
    "MultiTransect",
    "CrossSection",
    "service",
    "cli",
    "sample_data",
]
