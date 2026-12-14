from drivelab.datasets.nuscenes import LoadNuScenesMapVectors as BaseMapVectors
from drivelab.datasets.nuscenes import PackMapDetInputs as BasePackInputs
from drivelab.geometry.vectors import MAP_CLASSES, resample_line

__all__ = ["MAP_CLASSES", "LoadNuScenesMapVectors", "PackMapDetInputs", "resample_line"]


class LoadNuScenesMapVectors(BaseMapVectors):
    """Load camera-only vector targets without a BEV raster."""


class PackMapDetInputs(BasePackInputs):
    """Pack sparse-camera data samples using their historical config path."""
