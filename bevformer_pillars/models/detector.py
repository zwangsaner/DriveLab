# Copyright (c) OpenMMLab. All rights reserved.
import math

from mmengine.registry import MODELS
from torch.nn import functional as F

from mmdet3d.models import Base3DDetector

from .encoders.pillar import KeyframeHeightOffsets, KeyframeHeightPrior, build_pillar_projection
from .encoders.view_transform import augmented_camera_projection
from .pretrained import branch_checkpoint, read_branch_weights

_TASK_HEADS = ("bbox_head", "map_head", "occ_head")


@MODELS.register_module()
class BEVFormerPillarFusion(Base3DDetector):
    """Fuse camera BEV features and PointPillars for the configured tasks."""

    def __init__(
        self,
        data_preprocessor,
        img_backbone,
        img_neck,
        view_transform,
        pts_voxel_encoder,
        pts_middle_encoder,
        fusion_layer,
        pts_backbone=None,
        pts_neck=None,
        pillar_layer=None,
        bbox_head=None,
        init_cfg=None,
        camera_pretrained=None,
        lidar_pretrained=None,
        map_head=None,
        occ_head=None,
        trainable_modules=None,
        occ_bev_grad_scale=1.0,
        head_bev_windows=None,
        perspective_head=None,
        lidar_height_prior_weight=0.0,
        lidar_height_max_offset=0.0,
        sparse_depth_head=None,
        pillar_bev_encoder=None,
        lidar_backbone=None,
        lidar_neck=None,
    ):
        if pillar_layer is None:
            raise TypeError("pillar_layer is required.")
        if data_preprocessor.get("voxel", False):
            raise ValueError("PointToPillars requires raw point input. Set data_preprocessor.voxel=False.")
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        camera = branch_checkpoint(camera_pretrained, ("img_backbone", "img_neck", "view_transform"))
        lidar_modules = ("pts_voxel_encoder", "pillar_downsample")
        if pillar_bev_encoder is not None:
            lidar_modules += ("pillar_bev_encoder",)
        if lidar_backbone is not None:
            lidar_modules += ("lidar_backbone", "lidar_neck")
        lidar = branch_checkpoint(lidar_pretrained, lidar_modules)
        self._branch_checkpoints = [cfg for cfg in (camera, lidar) if cfg]
        self.img_backbone = MODELS.build(img_backbone)
        self.img_neck = MODELS.build(img_neck)
        self.view_transform = MODELS.build(view_transform)
        self.pillar_layer = MODELS.build(pillar_layer)
        self.pts_voxel_encoder = MODELS.build(pts_voxel_encoder)
        self.pts_middle_encoder = MODELS.build(pts_middle_encoder)

        bev_shape = tuple(self.view_transform.bev_shape)
        if not math.isfinite(lidar_height_prior_weight) or lidar_height_prior_weight < 0:
            raise ValueError("lidar_height_prior_weight must be finite and nonnegative.")
        if not math.isfinite(lidar_height_max_offset) or lidar_height_max_offset < 0:
            raise ValueError("lidar_height_max_offset must be finite and nonnegative.")
        if (lidar_height_prior_weight or lidar_height_max_offset) and getattr(self.view_transform, "temporal", False):
            raise ValueError("Keyframe LiDAR height guidance requires single-frame camera encoding.")
        self.lidar_height_prior = None
        self.lidar_height_offsets = None
        bev_range = self.view_transform.point_cloud_range
        if lidar_height_prior_weight:
            self.lidar_height_prior = KeyframeHeightPrior(bev_range, bev_shape, lidar_height_prior_weight)
        if lidar_height_max_offset:
            self.lidar_height_offsets = KeyframeHeightOffsets(bev_range, bev_shape, lidar_height_max_offset)
        pillar_channels = fusion_layer["in_channels"][1] if lidar_backbone is None else lidar_backbone["in_channels"]
        self.pillar_resampler, self.pillar_downsample = build_pillar_projection(
            self.pillar_layer,
            self.pts_middle_encoder,
            pts_voxel_encoder,
            bev_range=self.view_transform.point_cloud_range,
            bev_shape=bev_shape,
            out_channels=pillar_channels,
        )
        self.pillar_bev_encoder = (
            MODELS.build(pillar_bev_encoder, default_args=dict(channels=pillar_channels))
            if pillar_bev_encoder is not None
            else None
        )
        self.lidar_backbone = MODELS.build(lidar_backbone) if lidar_backbone is not None else None
        self.lidar_neck = MODELS.build(lidar_neck) if lidar_neck is not None else None
        if self.lidar_backbone is not None:
            nx, ny = bev_shape
            stride = math.prod(lidar_backbone["layer_strides"])
            self._lidar_bev_padding = (0, -nx % stride, 0, -ny % stride)
        self.fusion_layer = MODELS.build(fusion_layer)
        self.pts_backbone = MODELS.build(pts_backbone) if pts_backbone is not None else None
        self.pts_neck = MODELS.build(pts_neck) if pts_neck is not None else None
        self.bbox_head = MODELS.build(bbox_head) if bbox_head is not None else None
        self.perspective_head = (
            MODELS.build(perspective_head) if bbox_head is not None and perspective_head is not None else None
        )
        self.map_head = MODELS.build(map_head) if map_head is not None else None
        self._head_bev_windows = {}
        for name, bounds in (head_bev_windows or {}).items():
            if name not in ("bbox_head", "map_head"):
                raise ValueError(f"A BEV window is only supported for box and map heads, got {name!r}.")
            if len(bounds) != 2 or any(
                not 0 <= start < stop <= size for (start, stop), size in zip(bounds, bev_shape, strict=True)
            ):
                raise ValueError(f"Invalid {name} BEV window {bounds!r} for {bev_shape}.")
            self._head_bev_windows[name] = tuple(slice(start, stop) for start, stop in bounds)
        if occ_head is not None and ("roi_xy" in occ_head or "output_resolution" in occ_head):
            occ_head = dict(
                occ_head,
                bev_shape=bev_shape,
                bev_grid_range=self.view_transform.point_cloud_range,
            )
        self.occ_head = MODELS.build(occ_head) if occ_head is not None else None
        self.sparse_depth_head = MODELS.build(sparse_depth_head) if sparse_depth_head is not None else None
        if not 0 < occ_bev_grad_scale < float("inf"):
            raise ValueError("occ_bev_grad_scale must be finite and positive.")
        self.occ_bev_grad_scale = occ_bev_grad_scale

        children = dict(self.named_children())
        children.pop("data_preprocessor", None)
        frozen = set()
        if trainable_modules is not None:
            trainable_modules = set(trainable_modules)
            if not trainable_modules or trainable_modules - children.keys():
                raise ValueError("trainable_modules must name existing model components.")
            frozen.update(children.keys() - trainable_modules)
        self._frozen_modules = tuple(name for name in children if name in frozen)
        for name in self._frozen_modules:
            children[name].requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        for name in self._frozen_modules:
            getattr(self, name).eval()
        return self

    def init_weights(self):
        if self.is_init or not self._branch_checkpoints:
            return super().init_weights()
        # Validate both sources first so an incompatible second checkpoint
        # leaves the first branch untouched and initialization can be retried.
        branches = [read_branch_weights(self, **cfg) for cfg in self._branch_checkpoints]
        for modules in branches:
            backbone = modules.get("img_backbone", {})
            if backbone and all(
                name in backbone or name.endswith(".num_batches_tracked") for name in self.img_backbone.state_dict()
            ):
                # A complete backbone transfer also works offline. A partial
                # transfer overlays the configured initialization instead.
                self.img_backbone.init_cfg = None
        super().init_weights()
        for modules in branches:
            for name, tensors in modules.items():
                getattr(self, name).load_state_dict(tensors, strict=False)

    def _image_features(self, imgs):
        batch, cameras = imgs.shape[:2]
        levels = self.img_neck(self.img_backbone(imgs.flatten(0, 1)))
        count = self.view_transform.num_image_levels
        if count > len(levels):
            raise ValueError("The image FPN must provide all levels requested by BEVFormer.")
        if count == 1:
            return levels[0].unflatten(0, (batch, cameras))
        return tuple(level.unflatten(0, (batch, cameras)) for level in levels[:count])

    def extract_img_feat(self, imgs, metas):
        return self.view_transform(self._image_features(imgs), metas, imgs.shape[-2:])

    def _camera_bev(self, image_features, metas, canvas_shape, inputs, **view_options):
        return self.view_transform(image_features, metas, canvas_shape, **view_options)

    @staticmethod
    def _lidar_input(inputs):
        return inputs["points"] if "points" in inputs else inputs["voxels"]

    def _pack_pillars(self, points):
        if isinstance(points, dict):
            # Accept single-height pillars packed by earlier callers.
            features, counts = points["voxels"], points["num_points"]
            coords = points["coors"]
            if coords[:, 1].any():
                raise ValueError("Packed pillar coordinates must have z=0.")
            return features, counts, coords
        return self.pillar_layer(points)

    def extract_pts_feat(self, points, batch_size):
        return self._encode_pillars(*self._pack_pillars(points), batch_size)

    def _encode_pillars(self, features, counts, coords, batch_size):
        pillars = self.pts_voxel_encoder(features, counts, coords)
        pillar_yx = self.pts_middle_encoder(pillars, coords, batch_size)
        pooled = self.pillar_resampler(pillar_yx)
        lidar_yx = self.pillar_downsample(pooled)
        if self.pillar_bev_encoder is not None:
            lidar_yx = self.pillar_bev_encoder(lidar_yx)
        if self.lidar_backbone is not None:
            ny, nx = lidar_yx.shape[-2:]
            # Pad the upper edges so the FPN scales agree and the grid origin stays fixed.
            if any(self._lidar_bev_padding):
                lidar_yx = F.pad(lidar_yx, self._lidar_bev_padding)
            (lidar_yx,) = self.lidar_neck(self.lidar_backbone(lidar_yx))
            lidar_yx = lidar_yx[..., :ny, :nx]
        return lidar_yx.transpose(2, 3).contiguous()

    def extract_feat(self, batch_inputs_dict, batch_data_samples):
        metas = [sample.metainfo for sample in batch_data_samples]
        imgs = batch_inputs_dict["imgs"]
        return self._shared_features(self._image_features(imgs), metas, imgs.shape[-2:], batch_inputs_dict)

    def _shared_features(self, features, metas, canvas_shape, inputs, **view_options):
        if self.lidar_height_prior is None and self.lidar_height_offsets is None:
            camera_xy = self._camera_bev(features, metas, canvas_shape, inputs, **view_options)
            return self._fuse_bev(camera_xy, inputs)

        pillars = self._pack_pillars(self._lidar_input(inputs))
        height_inputs = (*pillars, len(metas), self.view_transform.reference_points[0, :, 2])
        height_bias = None if self.lidar_height_prior is None else self.lidar_height_prior(*height_inputs)
        height_offsets = None if self.lidar_height_offsets is None else self.lidar_height_offsets(*height_inputs)
        camera_xy = self.view_transform(
            features,
            metas,
            canvas_shape,
            height_bias=height_bias,
            height_offsets=height_offsets,
            **view_options,
        )
        return self._fuse_bev(camera_xy, inputs, pillars=pillars)

    def _perspective_detections(self, features, metas, canvas_shape, samples=None, *, camera_projection=None):
        if self.perspective_head is None:
            return {}, {}
        proposals, losses = self.perspective_head(
            features[0] if isinstance(features, tuple) else features,
            metas,
            canvas_shape,
            self.bbox_head.bbox_coder.post_center_range,
            self.bbox_head.num_proposals // 2,
            samples=samples,
            camera_projection=camera_projection,
        )
        return dict(perspective=proposals), losses

    def _enabled_heads(self):
        return tuple(name for name in _TASK_HEADS if getattr(self, name) is not None)

    def _task_features(self, inputs, samples, heads, *, training=False):
        perspective = self.perspective_head is not None and "bbox_head" in heads
        depth_supervision = (
            training
            and self.training
            and (self.sparse_depth_head is not None and "sparse_depth_head" not in self._frozen_modules)
        )
        if not perspective and not depth_supervision:
            return self.extract_feat(inputs, samples), {}, {}
        imgs = inputs["imgs"]
        features = self._image_features(imgs)
        metas = [sample.metainfo for sample in samples]
        canvas = imgs.shape[-2:]
        camera_projection = augmented_camera_projection(metas, imgs.device)
        feats = self._shared_features(features, metas, canvas, inputs, camera_projection=camera_projection)
        bbox_kwargs, losses = {}, {}
        if perspective:
            supervised = training and "perspective_head" not in self._frozen_modules
            bbox_kwargs, losses = self._perspective_detections(
                features,
                metas,
                canvas,
                samples if supervised else None,
                camera_projection=camera_projection,
            )
        if depth_supervision:
            first_level = features[0] if isinstance(features, tuple) else features
            losses.update(
                self.sparse_depth_head.loss(
                    first_level,
                    inputs["points"],
                    metas,
                    canvas,
                    camera_projection=camera_projection,
                )
            )
        return feats, bbox_kwargs, losses

    def _fuse_bev(self, camera_xy, batch_inputs_dict, *, pillars=None):
        batch_size = camera_xy.shape[0]
        if pillars is None:
            lidar_xy = self.extract_pts_feat(self._lidar_input(batch_inputs_dict), batch_size)
        else:
            lidar_xy = self._encode_pillars(*pillars, batch_size)
        fused = self.fusion_layer([camera_xy, lidar_xy])
        if self.pts_backbone is not None:
            return self.pts_neck(self.pts_backbone(fused))
        return [fused]

    def _features_for_head(self, name, feats):
        window = self._head_bev_windows.get(name)
        if window is not None:
            levels = feats if name == "bbox_head" else feats[:1]
            grid = tuple(self.view_transform.bev_shape)
            if any(level.shape[-2:] != grid for level in levels):
                raise ValueError("BEV windows require head features on the shared BEV grid.")
            x, y = window
            feats = tuple(level[..., x, y].contiguous() for level in levels)
        return feats if name == "bbox_head" else feats[0]

    def loss(self, batch_inputs_dict, batch_data_samples, **kwargs):
        heads = self._enabled_heads()
        if not heads:
            raise ValueError("Training needs at least one of bbox_head, map_head or occ_head.")
        heads = tuple(name for name in heads if name not in self._frozen_modules)
        if not heads:
            raise ValueError("Training needs at least one trainable task head.")
        feats, bbox_kwargs, losses = self._task_features(
            batch_inputs_dict,
            batch_data_samples,
            heads,
            training=True,
        )
        for name in heads:
            head_feats = self._features_for_head(name, feats)
            if name == "occ_head" and self.occ_bev_grad_scale != 1.0:
                # Keep the forward features while rescaling the occupancy signal to the encoder.
                detached = head_feats.detach()
                head_feats = detached + (head_feats - detached) * self.occ_bev_grad_scale
            head_kwargs = bbox_kwargs if name == "bbox_head" else {}
            losses.update(getattr(self, name).loss(head_feats, batch_data_samples, **head_kwargs))
        return losses

    def predict(self, batch_inputs_dict, batch_data_samples, **kwargs):
        feats, bbox_kwargs, _ = self._task_features(
            batch_inputs_dict,
            batch_data_samples,
            self._enabled_heads(),
        )
        return self._predict_heads(feats, batch_data_samples, **bbox_kwargs)

    def _predict_heads(self, feats, samples, **bbox_kwargs):
        if self.bbox_head is not None:
            preds = self.bbox_head.predict(
                self._features_for_head("bbox_head", feats),
                [sample.metainfo for sample in samples],
                **bbox_kwargs,
            )
            samples = self.add_pred_to_datasample(samples, preds)
        if self.map_head is not None:
            maps = self.map_head.predict(self._features_for_head("map_head", feats))
            for sample, vectors in zip(samples, maps):
                sample.pred_map_vectors = vectors
        if self.occ_head is not None:
            occ_features = self._features_for_head("occ_head", feats)
            for sample, labels in zip(samples, self.occ_head.predict(occ_features)):
                sample.pred_occ_semantics = labels
                grid_range = getattr(self.occ_head, "output_grid_range", None)
                if grid_range is not None:
                    sample.set_metainfo(dict(occ_grid_range=grid_range))
        return samples

    def _forward(self, batch_inputs_dict, batch_data_samples=None):
        feats, bbox_kwargs, _ = self._task_features(
            batch_inputs_dict,
            batch_data_samples,
            self._enabled_heads(),
        )
        outputs = {}
        if self.bbox_head is not None:
            detection = self.bbox_head(
                self._features_for_head("bbox_head", feats),
                [s.metainfo for s in batch_data_samples],
                **bbox_kwargs,
            )
            if self.map_head is None and self.occ_head is None:
                return detection  # TransFusion's existing detection-only tensor API.
            outputs["detection"] = detection
        if self.map_head is not None:
            outputs["map"] = self.map_head(self._features_for_head("map_head", feats))
        if self.occ_head is not None:
            outputs["occ"] = self.occ_head(self._features_for_head("occ_head", feats))
        return outputs
