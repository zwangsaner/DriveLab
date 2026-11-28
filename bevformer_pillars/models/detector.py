# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np

from mmdet3d.models import Base3DDetector
from mmdet3d.registry import MODELS

from .encoders.pillar import PointToPillars, build_pillar_projection
from .pretrained import branch_checkpoint, read_branch_weights


@MODELS.register_module()
class BEVFormerPillarFusion(Base3DDetector):
    """BEVFusion with a single-frame camera encoder and PointPillars."""

    def __init__(
        self,
        data_preprocessor,
        img_backbone,
        img_neck,
        view_transform,
        pts_voxel_encoder,
        pts_middle_encoder,
        fusion_layer,
        pts_backbone,
        pts_neck,
        bbox_head=None,
        init_cfg=None,
        camera_pretrained=None,
        lidar_pretrained=None,
        pillar_layer=None,
        map_head=None,
        occ_head=None,
    ):
        if pillar_layer is None:
            # Earlier dumped configs described the same pillars using the
            # upstream preprocessor's single-height grid. Read their settings.
            old = data_preprocessor["voxel_layer"]
            if not np.allclose(old["voxel_size"], pts_voxel_encoder["voxel_size"]):
                raise ValueError("PFN and input pillar sizes must agree.")
            pillar_layer = dict(
                type=PointToPillars,
                pillar_size=old["voxel_size"][:2],
                point_cloud_range=old["point_cloud_range"],
                max_points_per_pillar=old["max_num_points"],
                max_pillars=old["max_voxels"],
            )
            data_preprocessor = dict(data_preprocessor, voxel=False)
        if data_preprocessor.get("voxel", False):
            raise ValueError(
                "PointToPillars requires raw point input. "
                "Set data_preprocessor.voxel=False."
            )
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        camera = branch_checkpoint(
            camera_pretrained, ("img_backbone", "img_neck", "view_transform")
        )
        lidar = branch_checkpoint(
            lidar_pretrained, ("pts_voxel_encoder", "pillar_downsample")
        )
        self._branch_checkpoints = [cfg for cfg in (camera, lidar) if cfg]
        self.img_backbone = MODELS.build(img_backbone)
        self.img_neck = MODELS.build(img_neck)
        self.view_transform = MODELS.build(view_transform)
        self.pillar_layer = MODELS.build(pillar_layer)
        # Keep the official CenterPoint state-dict path for the pillar PFN.
        self.pts_voxel_encoder = MODELS.build(pts_voxel_encoder)
        self.pts_middle_encoder = MODELS.build(pts_middle_encoder)

        bev_shape = tuple(self.view_transform.bev_shape)
        self.pillar_resampler, self.pillar_downsample = build_pillar_projection(
            self.pillar_layer,
            self.pts_middle_encoder,
            pts_voxel_encoder,
            bev_range=self.view_transform.point_cloud_range,
            bev_shape=bev_shape,
            out_channels=fusion_layer["in_channels"][1],
        )
        self.fusion_layer = MODELS.build(fusion_layer)
        self.pts_backbone = MODELS.build(pts_backbone)
        self.pts_neck = MODELS.build(pts_neck)
        self.bbox_head = MODELS.build(bbox_head) if bbox_head is not None else None
        self.map_head = MODELS.build(map_head) if map_head is not None else None
        if occ_head is not None and (
            "roi_xy" in occ_head or "output_resolution" in occ_head
        ):
            occ_head = dict(
                occ_head,
                bev_shape=bev_shape,
                bev_grid_range=self.view_transform.point_cloud_range,
            )
        self.occ_head = MODELS.build(occ_head) if occ_head is not None else None

    def init_weights(self):
        if self.is_init or not self._branch_checkpoints:
            return super().init_weights()
        # Validate both sources first so an incompatible second checkpoint
        # leaves the first branch untouched and initialization can be retried.
        branches = [
            read_branch_weights(self, **cfg) for cfg in self._branch_checkpoints
        ]
        for modules in branches:
            backbone = modules.get("img_backbone", {})
            if backbone and all(
                name in backbone or name.endswith(".num_batches_tracked")
                for name in self.img_backbone.state_dict()
            ):
                # A complete ResNet transfer also works offline. A partial
                # transfer overlays the configured initialization instead.
                self.img_backbone.init_cfg = None
        super().init_weights()
        for modules in branches:
            for name, tensors in modules.items():
                getattr(self, name).load_state_dict(tensors, strict=False)

    def _image_features(self, imgs):
        batch, cameras = imgs.shape[:2]
        levels = self.img_neck(self.img_backbone(imgs.flatten(0, 1)))
        return levels[0].unflatten(0, (batch, cameras))

    def extract_img_feat(self, imgs, metas):
        return self.view_transform(self._image_features(imgs), metas, imgs.shape[-2:])

    def extract_pts_feat(self, points, batch_size):
        if isinstance(points, dict):
            # Accept single-height pillars packed by earlier callers.
            features, counts = points["voxels"], points["num_points"]
            coords = points["coors"]
            if coords[:, 1].any():
                raise ValueError("Packed pillar coordinates must have z=0.")
        else:
            features, counts, coords = self.pillar_layer(points)
        if coords.shape[0]:
            pillars = self.pts_voxel_encoder(features, counts, coords)
        else:
            pillars = features.new_empty((0, self.pts_middle_encoder.in_channels))
        pillar_yx = self.pts_middle_encoder(pillars, coords, batch_size)
        pooled = self.pillar_resampler(pillar_yx)
        return self.pillar_downsample(pooled).transpose(2, 3).contiguous()

    def extract_feat(self, batch_inputs_dict, batch_data_samples):
        metas = [sample.metainfo for sample in batch_data_samples]
        camera_xy = self.extract_img_feat(batch_inputs_dict["imgs"], metas)
        return self._fuse_bev(camera_xy, batch_inputs_dict)

    def _fuse_bev(self, camera_xy, batch_inputs_dict):
        points = (
            batch_inputs_dict["points"]
            if "points" in batch_inputs_dict
            else batch_inputs_dict["voxels"]
        )
        lidar_xy = self.extract_pts_feat(points, camera_xy.shape[0])
        fused = self.fusion_layer([camera_xy, lidar_xy])
        return self.pts_neck(self.pts_backbone(fused))

    def loss(self, batch_inputs_dict, batch_data_samples, **kwargs):
        if self.bbox_head is None and self.map_head is None and self.occ_head is None:
            raise ValueError(
                "Training needs at least one of bbox_head, map_head or occ_head."
            )
        feats = self.extract_feat(batch_inputs_dict, batch_data_samples)
        losses = {}
        if self.bbox_head is not None:
            losses.update(self.bbox_head.loss(feats, batch_data_samples))
        if self.map_head is not None:
            losses.update(self.map_head.loss(feats[0], batch_data_samples))
        if self.occ_head is not None:
            losses.update(self.occ_head.loss(feats[0], batch_data_samples))
        return losses

    def predict(self, batch_inputs_dict, batch_data_samples, **kwargs):
        feats = self.extract_feat(batch_inputs_dict, batch_data_samples)
        return self._predict_heads(feats, batch_data_samples)

    def _predict_heads(self, feats, samples):
        if self.bbox_head is not None:
            preds = self.bbox_head.predict(
                feats, [sample.metainfo for sample in samples]
            )
            samples = self.add_pred_to_datasample(samples, preds)
        if self.map_head is not None:
            maps = self.map_head.predict(feats[0])
            for sample, vectors in zip(samples, maps):
                sample.pred_map_vectors = vectors
        if self.occ_head is not None:
            for sample, labels in zip(samples, self.occ_head.predict(feats[0])):
                sample.pred_occ_semantics = labels
                grid_range = getattr(self.occ_head, "output_grid_range", None)
                if grid_range is not None:
                    sample.set_metainfo(dict(occ_grid_range=grid_range))
        return samples

    def _forward(self, batch_inputs_dict, batch_data_samples=None):
        feats = self.extract_feat(batch_inputs_dict, batch_data_samples)
        outputs = {}
        if self.bbox_head is not None:
            detection = self.bbox_head(feats, [s.metainfo for s in batch_data_samples])
            if self.map_head is None and self.occ_head is None:
                return detection  # TransFusion's existing detection-only tensor API.
            outputs["detection"] = detection
        if self.map_head is not None:
            outputs["map"] = self.map_head(feats[0])
        if self.occ_head is not None:
            outputs["occ"] = self.occ_head(feats[0])
        return outputs
