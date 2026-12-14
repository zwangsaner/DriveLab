from mmengine.registry import METRICS

from drivelab.evaluation.occ_metric import Occ3DMetric as BaseOccMetric

from ..geometry.occ_grid import crop_full_bev_labels


@METRICS.register_module()
class Occ3DMetric(BaseOccMetric):
    """Align preloaded full-grid labels to the occupancy head's region."""

    def ground_truth(self, sample):
        gt = sample.get("gt_occ_semantics")
        if gt is None:
            return self.loader.annotations(sample)
        return crop_full_bev_labels(gt, self.loader.full_occ_shape, self.loader.output_xy)
