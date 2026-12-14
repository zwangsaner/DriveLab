# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.registry import DATA_SAMPLERS, DATASETS, MODELS

from drivelab.datasets.nuscenes import SceneSequentialSampler, TemporalDet3DDataPreprocessor, TemporalNuScenesDataset
from mmdet3d.datasets import NuScenesDataset

DATASETS.register_module(module=TemporalNuScenesDataset)
MODELS.register_module(module=TemporalDet3DDataPreprocessor)
DATA_SAMPLERS.register_module(module=SceneSequentialSampler)


@DATASETS.register_module()
class NuScenesSensorDataset(NuScenesDataset):
    """Load sensor records without parsing detection annotations."""

    def parse_ann_info(self, info):
        return None
