# Copyright (c) OpenMMLab. All rights reserved.
import torch

from mmdet3d.registry import MODELS

from .detector import BEVFormerPillarFusion


def _is_predecessor(prev, current):
    return (
        prev is not None
        and bool(current.get("prev_sample_token"))
        and current.get("timestamp") is not None
        and prev["scene_token"] == current["scene_token"]
        and prev["token"] == current["prev_sample_token"]
        and prev["timestamp"] < current["timestamp"]
    )


@MODELS.register_module()
class TemporalBEVFormerPillarFusion(BEVFormerPillarFusion):
    """Train on camera keyframe pairs and stream the camera BEV at prediction."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not self.view_transform.temporal:
            raise ValueError("Temporal fusion requires a temporal camera encoder.")
        self._prev_frames = {}

    def reset_history(self):
        self._prev_frames = {}

    def train(self, mode=True):
        if self.training != mode or mode:
            self.reset_history()
        return super().train(mode)

    def _apply(self, fn, *args, **kwargs):
        self.reset_history()
        return super()._apply(fn, *args, **kwargs)

    def _load_from_state_dict(self, *args, **kwargs):
        self.reset_history()
        return super()._load_from_state_dict(*args, **kwargs)

    def extract_img_feat(self, imgs, metas, prev_bev=None, prev_metas=None):
        """Encode normalized camera views with explicit, caller-owned memory."""
        return self.view_transform(
            self._image_features(imgs),
            metas,
            imgs.shape[-2:],
            prev_bev=prev_bev,
            prev_metas=prev_metas,
        )

    @torch.no_grad()
    def _encode_history(self, imgs, metas):
        # A shuffled training batch can contain only first frames on some ranks.
        # History must not update BatchNorm or enter SyncBN collectives.
        branches = (self.img_backbone, self.img_neck, self.view_transform)
        modes = [(m, m.training) for branch in branches for m in branch.modules()]
        try:
            for branch in branches:
                branch.eval()
            return self.extract_img_feat(imgs, metas)
        finally:
            for module, mode in modes:
                module.training = mode

    def _paired_history(self, inputs, metas):
        if "prev_imgs" not in inputs:
            return {}
        indices = inputs["prev_indices"]
        previous = [metas[i]["prev_camera_meta"] for i in indices]
        if not all(_is_predecessor(p, metas[i]) for p, i in zip(previous, indices)):
            raise ValueError(
                "History must be the preceding keyframe in the same scene."
            )
        encoded = self._encode_history(inputs["prev_imgs"], previous)
        return {
            i: (meta, bev) for i, meta, bev in zip(indices, previous, encoded.split(1))
        }

    def extract_feat(self, batch_inputs_dict, batch_data_samples):
        metas = [sample.metainfo for sample in batch_data_samples]
        imgs = batch_inputs_dict["imgs"]
        history = self._paired_history(batch_inputs_dict, metas)
        prev_bev, prev_metas = None, None
        if history:
            _, encoded = next(iter(history.values()))
            prev_bev = encoded.new_zeros((len(metas), *encoded.shape[1:]))
            prev_metas = [None] * len(metas)
            for i, (meta, bev) in history.items():
                prev_metas[i] = meta
                prev_bev[i : i + 1] = bev
        camera = self.extract_img_feat(imgs, metas, prev_bev, prev_metas)
        return self._fuse_bev(camera, batch_inputs_dict)

    def predict(self, batch_inputs_dict, batch_data_samples, **kwargs):
        imgs = batch_inputs_dict["imgs"]
        metas = [sample.metainfo for sample in batch_data_samples]
        features = self._image_features(imgs)
        # Keep just the active streams. Consecutive frames in the same batch
        # see the preceding output; different scenes never share a memory slot.
        scenes = {meta.get("scene_token") for meta in metas}
        state = {s: entry for s, entry in self._prev_frames.items() if s in scenes}
        supplied = self._paired_history(batch_inputs_dict, metas)
        cameras = []
        for i, meta in enumerate(metas):
            scene = meta.get("scene_token")
            prev_meta, prev_bev = state.get(scene, (None, None))
            if not _is_predecessor(prev_meta, meta):
                prev_meta, prev_bev = supplied.get(i, (None, None))
            bev = self.view_transform(
                features[i : i + 1],
                [meta],
                imgs.shape[-2:],
                prev_bev=prev_bev,
                prev_metas=[prev_meta] if prev_meta is not None else None,
            )
            cameras.append(bev)
            if scene and meta.get("token") and meta.get("timestamp") is not None:
                state[scene] = (meta, bev.detach())
        result = self._predict_heads(
            self._fuse_bev(torch.cat(cameras), batch_inputs_dict), batch_data_samples
        )
        self._prev_frames = state
        return result
