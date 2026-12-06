# Copyright (c) OpenMMLab. All rights reserved.
from collections import deque

import torch
from mmengine.registry import MODELS

from .detector import BEVFormerPillarFusion
from .encoders.view_transform import augmented_camera_projection


def _matches_history(prev, current, token):
    return (
        prev is not None
        and bool(token)
        and current.get("timestamp") is not None
        and prev["scene_token"] == current["scene_token"]
        and prev["token"] == token
        and prev["timestamp"] < current["timestamp"]
    )


@MODELS.register_module()
class TemporalBEVFormerPillarFusion(BEVFormerPillarFusion):
    """Train on camera keyframe pairs and stream the camera BEV at prediction."""

    def __init__(self, history_stride=1, **kwargs):
        super().__init__(**kwargs)
        if not self.view_transform.temporal:
            raise ValueError("Temporal fusion requires a temporal camera encoder.")
        if history_stride < 1:
            raise ValueError("history_stride must be at least one keyframe.")
        self.history_stride = history_stride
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

    def extract_img_feat(self, imgs, metas, prev_bev=None, prev_metas=None, *, return_memory=False):
        """Encode normalized camera views with explicit, caller-owned memory."""
        memory_options = dict(return_memory=True) if return_memory else {}
        return self.view_transform(
            self._image_features(imgs),
            metas,
            imgs.shape[-2:],
            prev_bev=prev_bev,
            prev_metas=prev_metas,
            **memory_options,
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

    def _paired_history(self, inputs, metas, *, needed_indices=None):
        if "prev_imgs" not in inputs:
            return {}
        indices = inputs["prev_indices"]
        previous = [metas[i]["prev_camera_meta"] for i in indices]
        for prev, i in zip(previous, indices):
            meta = metas[i]
            token = meta.get("history_sample_token", meta.get("prev_sample_token"))
            if not _matches_history(prev, meta, token):
                raise ValueError("History must match the sampled older keyframe in the same scene.")
        imgs = inputs["prev_imgs"]
        if needed_indices is not None:
            selected = [j for j, index in enumerate(indices) if index in needed_indices]
            if not selected:
                return {}
            if len(selected) < len(indices):
                imgs = imgs[selected]
                indices = [indices[j] for j in selected]
                previous = [previous[j] for j in selected]
        encoded = self._encode_history(imgs, previous)
        return {i: (meta, bev) for i, meta, bev in zip(indices, previous, encoded.split(1))}

    def _camera_bev(self, image_features, metas, canvas_shape, inputs, **view_options):
        history = self._paired_history(inputs, metas)
        prev_bev, prev_metas = None, None
        if history:
            _, encoded = next(iter(history.values()))
            prev_bev = encoded.new_zeros((len(metas), *encoded.shape[1:]))
            prev_metas = [None] * len(metas)
            for i, (meta, bev) in history.items():
                prev_metas[i] = meta
                prev_bev[i : i + 1] = bev
        return self.view_transform(
            image_features,
            metas,
            canvas_shape,
            prev_bev=prev_bev,
            prev_metas=prev_metas,
            **view_options,
        )

    def _plan_history(self, metas):
        """Find cache hits before encoding caller-supplied fallback images."""
        scenes = {meta.get("scene_token") for meta in metas} - {None, ""}
        state = {scene: deque(self._prev_frames.get(scene, ()), maxlen=self.history_stride) for scene in scenes}
        previous = []
        for i, meta in enumerate(metas):
            entries = state.get(meta.get("scene_token"))
            if entries and not _matches_history(entries[-1][0], meta, meta.get("prev_sample_token")):
                entries.clear()
            history = (None, None)
            if entries and len(entries) == self.history_stride:
                older_meta, older_bev = entries[0]
                if _matches_history(older_meta, meta, meta.get("history_sample_token", older_meta["token"])):
                    history = (older_meta, older_bev)
            previous.append(history)
            if entries is not None and meta.get("token") and meta.get("timestamp") is not None:
                # Refer to a frame in this batch until its BEV has been computed.
                entries.append((meta, i))
        return state, previous

    def predict(self, batch_inputs_dict, batch_data_samples, **kwargs):
        imgs = batch_inputs_dict["imgs"]
        metas = [sample.metainfo for sample in batch_data_samples]
        features = self._image_features(imgs)
        camera_projection = (
            augmented_camera_projection(metas, imgs.device) if self.perspective_head is not None else None
        )
        state, previous = self._plan_history(metas)
        needed_indices = {i for i, (_, memory) in enumerate(previous) if memory is None}
        supplied = self._paired_history(batch_inputs_dict, metas, needed_indices=needed_indices)
        cameras, memories = [], []
        cache_unfused = getattr(self.view_transform, "cache_unfused_bev", False)
        memory_options = dict(return_memory=True) if cache_unfused else {}
        for i, meta in enumerate(metas):
            prev_meta, prev_bev = previous[i]
            if isinstance(prev_bev, int):
                prev_bev = memories[prev_bev]
            elif prev_bev is None:
                prev_meta, prev_bev = supplied.get(i, (None, None))
            frame_features = (
                tuple(level[i : i + 1] for level in features) if isinstance(features, tuple) else features[i : i + 1]
            )
            frame_options = memory_options.copy()
            if camera_projection is not None:
                frame_options["camera_projection"] = tuple(tensor[i : i + 1] for tensor in camera_projection)
            encoded = self.view_transform(
                frame_features,
                [meta],
                imgs.shape[-2:],
                prev_bev=prev_bev,
                prev_metas=[prev_meta] if prev_meta is not None else None,
                **frame_options,
            )
            bev, memory = encoded if cache_unfused else (encoded, encoded)
            cameras.append(bev)
            memories.append(memory.detach())
        bbox_kwargs, _ = self._perspective_detections(
            features,
            metas,
            imgs.shape[-2:],
            camera_projection=camera_projection,
        )
        camera_batch = cameras[0] if len(cameras) == 1 else torch.cat(cameras)
        result = self._predict_heads(
            self._fuse_bev(camera_batch, batch_inputs_dict),
            batch_data_samples,
            **bbox_kwargs,
        )
        # Commit the cache only after a successful prediction.
        self._prev_frames = {
            scene: deque(
                ((meta, memories[value] if isinstance(value, int) else value) for meta, value in entries),
                maxlen=entries.maxlen,
            )
            for scene, entries in state.items()
        }
        return result
