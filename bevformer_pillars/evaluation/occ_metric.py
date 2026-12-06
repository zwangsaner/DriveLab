# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
from mmengine.evaluator import BaseMetric
from mmengine.registry import METRICS, TRANSFORMS

from mmdet3d.evaluation.functional.seg_eval import fast_hist, per_class_iou

from ..geometry.occ_grid import crop_full_bev_labels


@METRICS.register_module()
class Occ3DMetric(BaseMetric):
    """Occupancy IoU on supervised voxels of the prediction grid."""

    default_prefix = "occ"

    def __init__(self, target, num_classes=18, free_class=None, report_foreground_recall=False, **kwargs):
        super().__init__(**kwargs)
        self.loader = TRANSFORMS.build(target)
        self.num_classes = num_classes
        self.free_class = num_classes - 1 if free_class is None else free_class
        self.report_foreground_recall = report_foreground_recall
        if not 0 <= self.free_class < num_classes:
            raise ValueError("free_class must be a valid semantic class index.")
        groups = getattr(self.loader, "class_groups", None)
        if groups is not None and (self.num_classes != len(groups) or self.free_class != 0):
            raise ValueError("Grouped PanoBench targets require the same evaluator class count and free_class=0.")

    def process(self, data_batch, data_samples):
        n = self.num_classes
        for sample in data_samples:
            pred_range = sample.get("occ_grid_range")
            if pred_range is not None and not np.allclose(
                pred_range, self.loader.output_grid_range, atol=1e-6, rtol=0
            ):
                raise ValueError(
                    "Occupancy prediction and target physical grid bounds must match."
                )
            gt = sample.get("gt_occ_semantics")
            if gt is None:
                gt = self.loader.annotations(sample)
            else:
                gt = crop_full_bev_labels(
                    gt, self.loader.full_occ_shape, self.loader.output_xy
                )
            pred = sample["pred_occ_semantics"].detach().cpu().numpy()
            gt = gt.detach().cpu().numpy()
            if pred.shape != gt.shape or pred.shape != self.loader.shape:
                raise ValueError(
                    f"Occupancy prediction and target grids must both have XYZ shape "
                    f"{self.loader.shape}, got {tuple(pred.shape)} and {tuple(gt.shape)}."
                )
            keep = gt != 255
            labels, predictions = gt[keep], pred[keep]
            # An invalid prediction can index a different ground-truth row
            # after fast_hist flattens the pair into a single bin.
            if ((labels < 0) | (labels >= n) | (predictions < 0) | (predictions >= n)).any():
                raise ValueError("Occupancy class indices must fit the configured number of classes.")
            self.results.append(fast_hist(predictions, labels, n))

    def compute_metrics(self, results):
        hist = np.sum(results, axis=0)
        with np.errstate(invalid="ignore"):
            iou = per_class_iou(hist)
        foreground = np.arange(self.num_classes) != self.free_class
        occupied = iou[foreground]
        metrics = {
            "mIoU": float(np.nanmean(occupied))
            if np.isfinite(occupied).any()
            else float("nan"),
            **{f"IoU/{i}": float(score) for i, score in enumerate(iou)},
        }
        if self.report_foreground_recall:
            occupied_rows = hist[foreground]
            total = occupied_rows.sum()
            metrics["foreground_recall"] = (
                float(occupied_rows[:, foreground].sum() / total) if total else float("nan")
            )
        return metrics
