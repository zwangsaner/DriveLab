# Copyright (c) OpenMMLab. All rights reserved.
from collections import defaultdict

from mmengine.dataset import Compose
from mmengine.dist import get_dist_info
from mmengine.fileio import join_path, load
from mmengine.registry import DATA_SAMPLERS, DATASETS, MODELS
from torch.utils.data import Sampler

from mmdet3d.datasets import NuScenesDataset
from mmdet3d.models.data_preprocessors import Det3DDataPreprocessor

from ..geometry.frames import keyframe_lidar2ego


@DATASETS.register_module()
class NuScenesSensorDataset(NuScenesDataset):
    """Load sensor records without parsing detection annotations."""

    def parse_ann_info(self, info):
        return None


class _TemporalPipeline(Compose):
    """Carry scene links through packing with the frame record the pipeline already receives."""

    def __call__(self, record):
        keys = ("scene_token", "token", "prev_sample_token", "history_sample_token", "timestamp")
        links = {key: record[key] for key in keys if key in record}
        previous = record.get("previous_camera")
        packed = super().__call__(record)
        if packed is not None:
            packed["data_samples"].set_metainfo(links)
            if previous is not None:
                packed["previous_camera"] = previous
        return packed


@DATASETS.register_module()
class TemporalNuScenesDataset(NuScenesDataset):
    """Pair anchors with a camera keyframe at a fixed lag in the same scene."""

    def __init__(
        self,
        *args,
        history_pipeline=None,
        history_stride=1,
        metadata_version="v1.0-trainval",
        with_det_annotations=True,
        **kwargs,
    ):
        self.history_pipeline = Compose(history_pipeline) if history_pipeline is not None else None
        if history_stride < 1:
            raise ValueError("history_stride must be at least one keyframe.")
        self.history_stride = history_stride
        self.metadata_version = metadata_version
        self.with_det_annotations = with_det_annotations
        super().__init__(*args, **kwargs)
        self.pipeline = _TemporalPipeline(self.pipeline.transforms)

    def parse_ann_info(self, info):
        return super().parse_ann_info(info) if self.with_det_annotations else None

    def load_data_list(self):
        records = super().load_data_list()
        by_token = {record["token"]: record for record in records}
        table = None
        for record in records:
            links = record
            if "scene_token" not in record or not ("prev" in record or "prev_sample_token" in record):
                if table is None:
                    path = join_path(self.data_root, self.metadata_version, "sample.json")
                    table = {r["token"]: r for r in load(path, backend_args=self.backend_args)}
                links = table[record["token"]]
            record["scene_token"] = links["scene_token"]
            record["prev_sample_token"] = links.get("prev_sample_token", links.get("prev")) or ""
        if self.history_pipeline is None and self.history_stride == 1:
            return records
        for record in records:
            prev = record
            for _ in range(self.history_stride):
                older = by_token.get(prev["prev_sample_token"])
                if older is not None and (
                    older["scene_token"] != record["scene_token"] or older["timestamp"] >= prev["timestamp"]
                ):
                    raise ValueError(f"Invalid previous keyframe for {record['token']}.")
                prev = older
                if prev is None:
                    break
            if self.history_stride != 1:
                record["history_sample_token"] = prev["token"] if prev is not None else ""
            if self.history_pipeline is not None and prev is not None:
                # Keep only previous sensor metadata. No sweeps, map, boxes or Occ labels.
                record["previous_camera"] = dict(
                    images=prev["images"],
                    ego2global=prev["ego2global"],
                    lidar2ego=keyframe_lidar2ego(prev),
                    token=prev["token"],
                    scene_token=prev["scene_token"],
                    timestamp=prev["timestamp"],
                )
        return records

    def prepare_data(self, index):
        packed = super().prepare_data(index)
        if packed is None:
            return None
        prev = packed.pop("previous_camera", None)
        if self.history_pipeline is not None:
            packed["inputs"]["prev_img"] = None
            if prev is not None:
                sample = packed["data_samples"]
                # The two local grids share a training augmentation. Each image
                # still carries its own sampled flip/crop and actual calibration.
                prev["lidar_aug_matrix"] = sample.lidar_aug_matrix.copy()
                history = self.history_pipeline(prev)
                packed["inputs"]["prev_img"] = history["inputs"]["img"]
                sample.set_metainfo(dict(prev_camera_meta=history["data_samples"].metainfo))
        return packed


@MODELS.register_module()
class TemporalDet3DDataPreprocessor(Det3DDataPreprocessor):
    """Normalize available history with the same image preprocessor as the anchor."""

    def simple_process(self, data, training=False):
        if "prev_img" not in data["inputs"]:
            return super().simple_process(data, training)
        inputs = dict(data["inputs"])
        previous = inputs.pop("prev_img")
        output = super().simple_process(dict(data, inputs=inputs), training)
        indices = [i for i, img in enumerate(previous) if img is not None]
        if indices:
            images = [previous[i] for i in indices]
            output["inputs"]["prev_imgs"] = self.collate_data(dict(inputs=dict(img=images)))["inputs"]["imgs"]
            output["inputs"]["prev_indices"] = indices
        return output


@DATA_SAMPLERS.register_module()
class SceneSequentialSampler(Sampler):
    """Evaluate complete scenes in timestamp order on one rank per scene."""

    def __init__(self, dataset, seed=None):
        rank, world_size = get_dist_info()
        scenes = defaultdict(list)
        for i in range(len(dataset)):
            record = dataset.get_data_info(i)
            scenes[record["scene_token"]].append((record["timestamp"], i))
        self.indices = [i for scene in list(scenes.values())[rank::world_size] for _, i in sorted(scene)]

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)
