from mmengine.registry import HOOKS

from drivelab.engine.tracking import DEFAULT_PLOT_ORDER, configure_local_trackio, select_trackio_metrics
from drivelab.engine.trackio_hook import TrackioHook as BaseTrackioHook

__all__ = ["DEFAULT_PLOT_ORDER", "TrackioHook", "configure_local_trackio", "select_trackio_metrics"]


@HOOKS.register_module()
class TrackioHook(BaseTrackioHook):
    """Include the LiDAR cloud in fusion previews."""

    default_project = "bevformer-pillars"
    show_lidar = True
    history_attribute = "_prev_frames"
