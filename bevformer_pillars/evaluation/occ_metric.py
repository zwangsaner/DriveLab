# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
import torch

from mmdet3d.registry import METRICS, TRANSFORMS
from mmengine.evaluator import BaseMetric

from ..datasets.occ_data import LoadOcc3D
from ..geometry.occ_grid import crop_full_bev_labels


@METRICS.register_module()
class Occ3DMetric(BaseMetric):
    """Occupancy IoU on supervised voxels of the prediction grid."""

    default_prefix = "occ"

    def __init__(self, target, num_classes=18, **kwargs):
        super().__init__(**kwargs)
        self.loader: LoadOcc3D = TRANSFORMS.build(target)
        self.num_classes = num_classes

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
            pred = sample["pred_occ_semantics"].detach().cpu()
            gt = gt.detach().cpu()
            if pred.shape != gt.shape or pred.shape != self.loader.shape:
                raise ValueError(
                    f"Occupancy prediction and target grids must both have XYZ shape "
                    f"{self.loader.shape}, got {tuple(pred.shape)} and {tuple(gt.shape)}."
                )
            keep = gt != 255
            pairs = gt[keep].long() * n + pred[keep].long()
            self.results.append(
                torch.bincount(pairs, minlength=n * n).reshape(n, n).numpy()
            )

    def compute_metrics(self, results):
        hist = np.sum(results, axis=0)
        hits = np.diag(hist)
        union = hist.sum(0) + hist.sum(1) - hits
        iou = np.divide(hits, union, out=np.full(hits.shape, np.nan), where=union > 0)
        occupied = iou[:-1]  # Occ3D's last class is free space.
        return {
            "mIoU": float(np.nanmean(occupied))
            if np.isfinite(occupied).any()
            else float("nan"),
            **{f"IoU/{i}": float(score) for i, score in enumerate(iou)},
        }
