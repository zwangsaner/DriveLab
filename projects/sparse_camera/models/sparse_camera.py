"""Joint sparse camera detector, vector map and near-field occupancy."""

import numpy as np
import torch
from mmengine.registry import MODELS

from mmdet3d.models import Base3DDetector

from ..geometry.projection import augmented_camera_projection
from .encoders.sparse_camera import CameraEncoder
from .heads.sparse_blocks import SparseBlockHead
from .heads.sparse_camera import SparseBoxHead, SparseVectorHead


def _matches_history(prev, current, token):
    return (
        prev is not None
        and bool(token)
        and current.get("timestamp") is not None
        and prev["scene_token"] == current["scene_token"]
        and prev["token"] == token
        and prev["timestamp"] < current["timestamp"]
    )


def aligned_projection(previous, current, projection):
    """Transform current augmented ego points to the previous six camera views."""

    def frame(meta):
        return np.asarray(meta["ego2global"], dtype=np.float64) @ np.linalg.inv(meta["lidar_aug_matrix"])

    previous_from_current = np.linalg.solve(frame(previous), frame(current))
    if not np.isfinite(previous_from_current).all():
        raise ValueError("Nonfinite ego pose.")
    return projection @ projection.new_tensor(previous_from_current)


@MODELS.register_module()
class SparseCameraDetector(Base3DDetector):
    """Encode each view once. Only P4 and camera metadata persist across frames."""

    def __init__(
        self,
        data_preprocessor,
        image_size,
        backbone_depth=50,
        backbone_weights=None,
        bbox_head=None,
        map_head=None,
        occ_head=None,
        sparse_depth_head=None,
        init_cfg=None,
    ):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.image_size = tuple(image_size)
        if any(s % 32 or s <= 0 for s in image_size):
            raise ValueError("Camera height and width must be positive multiples of 32.")
        self.encoder = CameraEncoder(backbone_depth, backbone_weights)
        self.bbox_head = SparseBoxHead(image_size, **bbox_head) if bbox_head is not None else None
        self.map_head = SparseVectorHead(image_size, **map_head) if map_head is not None else None
        self.occ_head = SparseBlockHead(image_size, **occ_head) if occ_head is not None else None
        self.sparse_depth_head = MODELS.build(sparse_depth_head) if sparse_depth_head is not None else None
        self.reset_history()

    def reset_history(self):
        self._previous = None

    def train(self, mode=True):
        self.reset_history()
        return super().train(mode)

    def _apply(self, fn, *args, **kwargs):
        self.reset_history()
        return super()._apply(fn, *args, **kwargs)

    def _load_from_state_dict(self, *args, **kwargs):
        self.reset_history()
        return super()._load_from_state_dict(*args, **kwargs)

    def extract_feat(self, batch_inputs_dict, **kwargs):
        images = batch_inputs_dict["imgs"]
        if images.ndim != 5 or images.shape[1:] != (6, 3, *self.image_size):
            raise ValueError(f"Expected [B,6,3,{self.image_size[0]},{self.image_size[1]}] images.")
        p3, p4 = self.encoder(images.flatten(0, 1))
        return p3.unflatten(0, images.shape[:2]), p4.unflatten(0, images.shape[:2])

    def _decode(self, p3, p4, projection, history):
        return {
            name: head(p3, p4, projection, history)
            for name, head in (("det", self.bbox_head), ("map", self.map_head), ("occ", self.occ_head))
            if head is not None
        }

    def forward_deploy(self, images, projection, previous_p4, previous_projection):
        """Static B=1 graph. Previous projection already includes ego motion."""
        p3, p4 = self.encoder(images)
        out = self._decode(p3, p4, projection, (previous_p4, previous_projection))
        states, semantic = out["occ"]
        return (*out["det"][-1], *out["map"][-1], *states[-1], semantic, p4)

    def decode_deploy(self, outputs):
        """Host reference for the nine exported tensors. Keep P4 on the device for the next frame."""
        box, cls, quality, lines, xy, centres, presence, labels, _ = outputs
        return dict(
            pred_instances_3d=self.bbox_head.predict([(box, cls, quality)]),
            pred_map_vectors=self.map_head.predict([(lines, xy)]),
            pred_occ_blocks=self.occ_head.decode(centres, presence, labels),
        )

    @torch.no_grad()
    def _history(self, inputs, metas):
        if "prev_imgs" not in inputs:
            return {}
        indices = inputs["prev_indices"]
        prev = [metas[i]["prev_camera_meta"] for i in indices]
        modes = [(m, m.training) for m in self.encoder.modules()]
        try:
            self.encoder.eval()
            _, features = self.extract_feat(dict(imgs=inputs["prev_imgs"]))
        finally:
            for module, mode in modes:
                module.training = mode
        projections, _ = augmented_camera_projection(prev, features.device)
        return {
            i: (prior, feat, proj) for i, prior, feat, proj in zip(indices, prev, features, projections, strict=True)
        }

    def _batch(self, inputs, samples, *, stream=False):
        metas = [s.metainfo for s in samples]
        p3, p4 = self.extract_feat(inputs)
        cameras = augmented_camera_projection(metas, p3.device)
        supplied = {} if stream else self._history(inputs, metas)
        outputs = []
        for i, meta in enumerate(metas):
            projection = cameras[0][i]
            previous = self._previous if stream else supplied.get(i)
            token = meta.get("history_sample_token", meta.get("prev_sample_token"))
            history = (torch.zeros_like(p4[i]), torch.zeros_like(projection))
            if previous is not None and meta.get("scene_token") and _matches_history(previous[0], meta, token):
                try:
                    history = (previous[1], aligned_projection(previous[0], meta, previous[2]))
                except (KeyError, ValueError, np.linalg.LinAlgError):
                    if not stream:
                        raise
                    # Missing or corrupt odometry invalidates this frame pair only.
            elif previous is not None and not stream:
                raise ValueError("Training history must match the preceding sample in this scene.")
            outputs.append(self._decode(p3[i], p4[i], projection, history))
            if stream:
                self._previous = None
                if all(meta.get(k) is not None for k in ("scene_token", "token", "timestamp", "ego2global")):
                    self._previous = (meta, p4[i].detach().clone(), projection.detach())
        return outputs, p3, metas, cameras

    def loss(self, batch_inputs_dict, batch_data_samples, **kwargs):
        outputs, p3, metas, cameras = self._batch(batch_inputs_dict, batch_data_samples)
        losses = {}
        for result, sample in zip(outputs, batch_data_samples, strict=True):
            for name, head in (("det", self.bbox_head), ("map", self.map_head), ("occ", self.occ_head)):
                if head is not None:
                    for key, value in head.loss(result[name], sample).items():
                        losses[key] = losses.get(key, 0.0) + value / len(outputs)
        if self.sparse_depth_head is not None:
            # Raw nuScenes keyframes store ring index in the fifth column, not time lag.
            scans = [torch.cat((s[:, :4], torch.zeros_like(s[:, :1])), 1) for s in batch_inputs_dict["points"]]
            losses.update(self.sparse_depth_head.loss(p3, scans, metas, self.image_size, camera_projection=cameras))
        return losses

    def predict(self, batch_inputs_dict, batch_data_samples, **kwargs):
        outputs = self._batch(batch_inputs_dict, batch_data_samples, stream=True)[0]
        samples = batch_data_samples
        if self.bbox_head is not None:
            samples = self.add_pred_to_datasample(samples, [self.bbox_head.predict(out["det"]) for out in outputs])
        for result, sample in zip(outputs, samples, strict=True):
            if self.map_head is not None:
                sample.pred_map_vectors = self.map_head.predict(result["map"])
            if self.occ_head is not None:
                sample.pred_occ_blocks = self.occ_head.predict(result["occ"])
                sample.pred_occ_semantics = self.occ_head.evaluation_grid(sample.pred_occ_blocks)
                sample.set_metainfo(dict(occ_grid_range=self.occ_head.grid_range))
        return samples

    def _forward(self, batch_inputs_dict, batch_data_samples=None):
        return self._batch(batch_inputs_dict, batch_data_samples)[0]
