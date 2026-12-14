from drivelab.engine.tracking import DEFAULT_PLOT_ORDER, configure_local_trackio, select_trackio_metrics
from drivelab.engine.trackio_hook import TrackioHook as BaseTrackioHook

__all__ = ["DEFAULT_PLOT_ORDER", "TrackioHook", "configure_local_trackio", "select_trackio_metrics"]


class TrackioHook(BaseTrackioHook):
    """Report query occupancy while preserving the camera stream during previews."""

    default_project = "sparse-camera"
    default_occ_classes = 9
    default_free_class = 0
    history_attribute = "_previous"

    def occupancy_caption(self, model, sample):
        blocks = getattr(sample, "pred_occ_blocks", None)
        if not hasattr(blocks, "indices"):
            return ""
        count = len(blocks.indices)
        total = len(getattr(model.occ_head, "query", ()))
        return f"{count}/{total} active blocks" if total else f"{count} active blocks"
