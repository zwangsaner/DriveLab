# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
from scipy.spatial.distance import cdist

from mmdet3d.registry import METRICS
from mmengine.evaluator import BaseMetric

from ..datasets.map_data import MAP_CLASSES, LoadNuScenesMapVectors, resample_line


@METRICS.register_module()
class VectorMapMetric(BaseMetric):
    """Class-wise vector AP using symmetric Chamfer distance in metres."""

    default_prefix = "map"

    def __init__(
        self,
        data_root,
        point_cloud_range,
        version="v1.0-trainval",
        num_points=20,
        thresholds=(0.5, 1.0, 1.5),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.targets = LoadNuScenesMapVectors(
            data_root, point_cloud_range, num_points, version
        )
        self.thresholds = thresholds

    def process(self, data_batch, data_samples):
        for sample in data_samples:
            gt = sample.get("gt_map_vectors")
            if gt is None:
                gt, _ = self.targets.annotations(sample)
            pred = sample["pred_map_vectors"]
            self.results.append(
                tuple(
                    v.detach().cpu().numpy()
                    for v in (
                        pred["scores"],
                        pred["labels"],
                        pred["points"],
                        gt["labels"],
                        gt["points"],
                    )
                )
            )

    def compute_metrics(self, results):
        metrics, all_ap = {}, []
        for label, name in enumerate(MAP_CLASSES):
            entries, n_gt = [], 0
            for frame, result in enumerate(results):
                scores, labels, lines, targets, gt = result
                refs = [resample_line(p, 100) for p in gt[targets == label]]
                n_gt += len(refs)
                if refs:
                    lower, upper = np.min(refs, axis=1), np.max(refs, axis=1)
                for i in np.flatnonzero(labels == label):
                    p = resample_line(lines[i], 100)
                    distances = np.full(len(refs), np.inf)
                    if refs:
                        gap = np.maximum(lower - p.max(0), p.min(0) - upper)
                        nearby = np.linalg.norm(gap.clip(min=0), axis=1)
                        for j in np.flatnonzero(nearby <= max(self.thresholds)):
                            d = cdist(p, refs[j])
                            distances[j] = (d.min(0).mean() + d.min(1).mean()) / 2
                    j = int(np.argmin(distances)) if refs else -1
                    entries.append(
                        (scores[i], frame, j, distances[j] if refs else np.inf)
                    )
            entries.sort(key=lambda item: -item[0])
            ap = []
            for threshold in self.thresholds:
                seen, hits = set(), []
                for _, frame, index, distance in entries:
                    key = (frame, index)
                    hit = distance <= threshold and key not in seen
                    hits.append(hit)
                    if hit:
                        seen.add(key)
                tp = np.cumsum(hits, dtype=float)
                recall = np.r_[0.0, tp / max(n_gt, 1), 1.0]
                precision = np.r_[0.0, tp / np.arange(1, len(tp) + 1), 0.0]
                precision = np.maximum.accumulate(precision[::-1])[::-1]
                value = float(np.sum(np.diff(recall) * precision[1:]))
                metrics[f"{name}/AP@{threshold:g}m"] = value
                ap.append(value)
            metrics[f"{name}/AP"] = float(np.mean(ap))
            if n_gt:
                all_ap.extend(ap)
        metrics["mAP"] = float(np.mean(all_ap)) if all_ap else 0.0
        return metrics
