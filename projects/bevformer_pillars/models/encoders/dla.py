# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.registry import MODELS

from mmdet3d.models.backbones.dla import DLANet, Tree


@MODELS.register_module()
class DLA34(DLANet):
    """DLA-34 image features for the camera FPN at strides 8, 16 and 32."""

    def __init__(self, out_indices=(3, 4, 5), init_cfg=None):
        super().__init__(depth=34, out_indices=out_indices, norm_cfg=dict(type="BN"), init_cfg=init_cfg)
        for tree in self.modules():
            if isinstance(tree, Tree):
                if tree.downsample is not None:
                    # Match the stride-two convolution on odd image sizes.
                    tree.downsample.ceil_mode = True
                if tree.levels > 1:
                    # The child tree computes its own projection. Remove the unused parameters for DDP.
                    tree.project = None
        self.register_load_state_dict_pre_hook(self._convert_imagenet_keys)

    @staticmethod
    def imagenet_key(name):
        return name.replace(".norm", ".bn")

    @staticmethod
    def _convert_imagenet_keys(module, state, prefix, *args):
        for name in module.state_dict():
            source = module.imagenet_key(name)
            if source != name and prefix + source in state:
                state.setdefault(prefix + name, state.pop(prefix + source))
        # The classification head and the two unused parent projections are present in the original weights.
        unused = tuple(prefix + name for name in ("fc.", "level3.project.", "level4.project."))
        for name in tuple(state):
            if name.startswith(unused):
                del state[name]
