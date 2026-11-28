# Copyright (c) OpenMMLab. All rights reserved.
import torch
from projects.BEVFusion.bevfusion.transfusion_head import TransFusionHead
from projects.BEVFusion.bevfusion.utils import TransFusionBBoxCoder

from mmdet3d.models import draw_heatmap_gaussian, gaussian_radius
from mmdet3d.registry import MODELS, TASK_UTILS

from ...geometry.grid import cell_indices, metric_axis


@TASK_UTILS.register_module()
class AlignedTransFusionBBoxCoder(TransFusionBBoxCoder):
    """Encode metric XY in the shared BEV and apply its half-open inference ROI."""

    def encode(self, dst_boxes):
        targets = super().encode(dst_boxes)
        xy = dst_boxes[:, :2].double()
        size = xy.new_tensor(self.voxel_size[:2]) * self.out_size_factor
        targets[:, :2] = (xy - xy.new_tensor(self.pc_range[:2])) / size
        return targets

    def decode(self, heatmap, rot, dim, center, height, vel, filter=False):
        cell_xy = center.transpose(1, 2).double()
        size = cell_xy.new_tensor(self.voxel_size[:2]) * self.out_size_factor
        metric_xy = cell_xy * size + cell_xy.new_tensor(self.pc_range[:2])
        # The upstream decoder transforms center and dim in place. Prediction
        # tensors can also be reused for a second decode or for loss targets.
        predictions = super().decode(
            heatmap, rot, dim.clone(), center.clone(), height, vel, filter=False
        )
        if filter and self.post_center_range is None:
            raise ValueError("Filtering decoded boxes requires post_center_range.")
        bounds = cell_xy.new_tensor(self.post_center_range) if filter else None
        for i, (pred, xy) in enumerate(zip(predictions, metric_xy)):
            pred["bboxes"][:, :2] = xy
            if bounds is None:
                continue
            # The network regresses gravity-centre height. The public box tensor
            # stores bottom Z, while the dataset filters its gravity centres.
            # Classify the XY coordinates at the precision returned to callers.
            # A decoded 79.999997 m can round to the excluded 80 m boundary.
            xyz = torch.cat((pred["bboxes"][:, :2], height[i].T), dim=1).double()
            keep = ((xyz >= bounds[:3]) & (xyz < bounds[3:])).all(dim=1)
            if self.score_threshold:
                keep &= pred["scores"] > self.score_threshold
            predictions[i] = {key: value[keep] for key, value in pred.items()}
        return predictions


@MODELS.register_module()
class AlignedTransFusionHead(TransFusionHead):
    """Place dense detection targets on the same half-open grid as the BEV."""

    def get_targets_single(self, gt_instances_3d, preds_dict, batch_idx):
        boxes = gt_instances_3d.bboxes_3d
        if not len(boxes):
            # The upstream assigner returns max_overlaps=None for empty GT.
            # All queries supervise background and have zero box loss weight.
            dense = preds_dict["dense_heatmap"][:1]
            shape = (1, preds_dict["center"].size(-1))
            labels = dense.new_full(shape, self.num_classes, dtype=torch.long)
            regression = dense.new_zeros(
                (*shape, self.bbox_coder.code_size), dtype=torch.float32
            )
            return (
                labels,
                torch.ones_like(labels),
                regression,
                torch.zeros_like(regression),
                dense.new_zeros(shape),
                0,
                0.0,
                torch.zeros_like(dense),
            )

        targets = super().get_targets_single(gt_instances_3d, preds_dict, batch_idx)
        heatmap = targets[-1][0]
        cfg = self.train_cfg
        xy = boxes.gravity_center[:, :2].to(heatmap.device)
        dims = boxes.tensor[:, 3:5].to(heatmap.device)
        stride = cfg.out_size_factor
        edges = [
            metric_axis(cfg.point_cloud_range[i], n * stride, step=cfg.voxel_size[i])[
                ::stride
            ]
            for i, n in enumerate(heatmap.shape[1:])
        ]
        cells = cell_indices(xy, edges)

        # The upstream head builds assignment and heatmap targets together.
        # Reproduce its float32 scalar divisions to identify affected classes.
        old_origin = torch.tensor(cfg.point_cloud_range[:2], dtype=torch.float32)
        old_size = torch.tensor(cfg.voxel_size[:2], dtype=torch.float32)
        old_xy = torch.stack(
            [(xy[:, i] - old_origin[i]) / old_size[i] / stride for i in (0, 1)],
            dim=1,
        )
        labels = gt_instances_3d.labels_3d.to(heatmap.device)
        valid = (dims > 0).all(dim=1)
        changed = labels[valid & (old_xy.float().long() != cells).any(dim=1)].unique()
        for label in changed.tolist():
            # Same-class Gaussians are combined by maximum. Rebuild the entire
            # class plane so moving a peak also preserves overlapping targets.
            plane = heatmap[label].zero_()
            keep = valid & (labels == label)
            for center, box_size in zip(cells[keep], dims[keep]):
                width = box_size[0] / old_size[0] / stride
                length = box_size[1] / old_size[1] / stride
                radius = gaussian_radius((length, width), cfg.gaussian_overlap)
                draw_heatmap_gaussian(
                    plane, center[[1, 0]], max(cfg.min_radius, int(radius))
                )
        return targets
