# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn.functional as F
from mmengine.registry import MODELS, TASK_UTILS

from ...geometry.grid import cell_indices, metric_axis
from .transfusion_boxes import TransFusionBBoxCoder
from .transfusion_head import TransFusionHead


@TASK_UTILS.register_module()
class AlignedTransFusionBBoxCoder(TransFusionBBoxCoder):
    """Encode metric XY in the shared BEV and apply its half-open inference ROI."""

    def _encode_xy(self, xy):
        xy = xy.double()
        size = xy.new_tensor(self.voxel_size[:2]) * self.out_size_factor
        return (xy - xy.new_tensor(self.pc_range[:2])) / size

    def _decode_boxes(self, rot, dim, center, height, vel):
        cell_xy = center.transpose(1, 2).double()
        size = cell_xy.new_tensor(self.voxel_size[:2]) * self.out_size_factor
        metric_xy = cell_xy * size + cell_xy.new_tensor(self.pc_range[:2])
        boxes = self._pack_boxes(center, height, dim.exp(), rot, vel)
        # Cast the computed XY to the same promoted dtype as the other box fields.
        boxes[..., :2] = metric_xy
        return boxes

    def decode(self, heatmap, rot, dim, center, height, vel, filter=False):
        predictions = super().decode(heatmap, rot, dim, center, height, vel, filter=False)
        if not filter:
            return predictions
        if self.post_center_range is None:
            raise ValueError("Filtering decoded boxes requires post_center_range.")
        bounds = center.new_tensor(self.post_center_range, dtype=torch.float64)
        for i, pred in enumerate(predictions):
            # The network regresses gravity-centre height. The public box tensor
            # stores bottom Z, while the dataset filters its gravity centres.
            # Classify the XY coordinates at the precision returned to callers.
            # A decoded 79.999997 m can round to the excluded 80 m boundary.
            xyz = torch.cat((pred["bboxes"][:, :2], height[i].T), dim=1).double()
            keep = ((xyz >= bounds[:3]) & (xyz < bounds[3:])).all(dim=1)
            if self.score_threshold is not None:
                keep &= pred["scores"] > self.score_threshold
            predictions[i] = {key: value[keep] for key, value in pred.items()}
        return predictions


@MODELS.register_module()
class AlignedTransFusionHead(TransFusionHead):
    """Place dense detection targets on the same half-open grid as the BEV."""

    def forward(self, feats, metas, perspective=None):
        if perspective is None:
            return super().forward(feats, metas)

        # Use both BEV heatmap seeds and view-dependent 3D centres in the same decoder.
        fused = self.shared_conv(feats if isinstance(feats, torch.Tensor) else feats[0])
        batch, channels, nx, ny = fused.shape
        values = fused.flatten(2)
        bev_pos = self.bev_pos.to(fused.device).expand(batch, -1, -1)
        with torch.autocast(fused.device.type, enabled=False):
            dense_heatmap = self.heatmap_head(fused.float())
        heatmap = dense_heatmap.detach().sigmoid()
        maxima = F.max_pool2d(heatmap, self.nms_kernel_size, stride=1, padding=self.nms_kernel_size // 2)
        if self.test_cfg.dataset == "nuScenes":
            maxima[:, 8:10] = heatmap[:, 8:10]
        elif self.test_cfg.dataset == "Waymo":
            maxima[:, 1:3] = heatmap[:, 1:3]
        heatmap = (heatmap * (heatmap == maxima)).flatten(2)
        indices = heatmap.flatten(1).topk(self.num_proposals).indices
        labels, cells = indices // (nx * ny), indices % (nx * ny)
        query_pos = bev_pos.gather(1, cells[..., None].expand(-1, -1, 2))
        query_feat = values.gather(2, cells[:, None].expand(-1, channels, -1))
        prior = heatmap.gather(2, cells[:, None].expand(-1, self.num_classes, -1))

        xy, view_labels, view_scores = perspective
        count = xy.shape[1]
        if count:
            keep_bev = self.num_proposals - count
            scale = xy.new_tensor(self.bbox_coder.voxel_size[:2]) * self.bbox_coder.out_size_factor
            view_pos = (xy - xy.new_tensor(self.bbox_coder.pc_range[:2])) / scale
            valid = (view_scores > 0) & ((view_pos >= 0) & (view_pos < xy.new_tensor((nx, ny)))).all(-1)
            view_pos = torch.where(valid[..., None], view_pos, query_pos[:, keep_bev:])
            grid = (view_pos / xy.new_tensor((nx, ny)) * 2 - 1).flip(-1)
            view_feat = F.grid_sample(fused.float(), grid.unsqueeze(2), align_corners=False).squeeze(-1)
            view_feat = torch.where(valid[:, None], view_feat.to(fused.dtype), query_feat[:, :, keep_bev:])
            query_feat = torch.cat((query_feat[:, :, :keep_bev], view_feat), dim=2)
            query_pos = torch.cat((query_pos[:, :keep_bev], view_pos), dim=1)
            labels = torch.cat((labels[:, :keep_bev], torch.where(valid, view_labels, labels[:, keep_bev:])), dim=1)
            # The stage-two logits score the camera proposals after BEV refinement.
            prior = torch.cat((prior[:, :, :keep_bev], torch.where(valid[:, None], 1.0, prior[:, :, keep_bev:])), dim=2)

        outputs = self._decode_queries(query_feat, query_pos, labels, values, bev_pos)
        return ([self._collect_predictions(outputs, dense_heatmap, prior)],)

    def loss(self, batch_feats, batch_data_samples, perspective=None):
        if perspective is None:
            return super().loss(batch_feats, batch_data_samples)
        preds = self(batch_feats, [sample.metainfo for sample in batch_data_samples], perspective=perspective)
        return self.loss_by_feat(preds, [sample.gt_instances_3d for sample in batch_data_samples])

    def predict(self, batch_feats, batch_input_metas, perspective=None):
        preds = self(batch_feats, batch_input_metas, perspective=perspective)
        return self.predict_by_feat(preds, batch_input_metas)

    def _decode_training_boxes(self, score, rot, dim, center, height, vel):
        if type(self.bbox_coder) is AlignedTransFusionBBoxCoder:
            # The assigner needs box geometry and consumes the class logits separately.
            return self.bbox_coder._decode_boxes(rot, dim, center, height, vel)[0]
        return super()._decode_training_boxes(score, rot, dim, center, height, vel)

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

        return super().get_targets_single(gt_instances_3d, preds_dict, batch_idx)

    def _heatmap_centers(self, xy, shape):
        cfg = self.train_cfg
        stride = cfg.out_size_factor
        edges = [
            metric_axis(cfg.point_cloud_range[i], n * stride, step=cfg.voxel_size[i])[
                ::stride
            ]
            for i, n in enumerate(shape)
        ]
        return cell_indices(xy, edges)
