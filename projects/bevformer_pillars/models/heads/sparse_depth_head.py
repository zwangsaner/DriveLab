"""Register the shared camera depth head for MMEngine configs."""

from mmengine.registry import MODELS

from drivelab.models.sparse_depth_head import SparseCameraDepthHead, sparse_depth_targets

MODELS.register_module(module=SparseCameraDepthHead)

__all__ = ["SparseCameraDepthHead", "sparse_depth_targets"]
