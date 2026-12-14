# Copyright (c) OpenMMLab. All rights reserved.
from collections.abc import Mapping
from os import PathLike

import torch
from mmengine.logging import print_log
from mmengine.runner import CheckpointLoader
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

from mmdet3d.models.voxel_encoders import HardVFE

from .encoders.dla import DLA34

_BEVFORMER_ENCODER = "pts_bbox_head.transformer.encoder.layers."
_BEVFORMER_LAYERS = {
    "cross_attn.offsets": "attentions.1.deformable_attention.sampling_offsets",
    "cross_attn.weights": ("attentions.1.deformable_attention.attention_weights"),
    "cross_attn.value_proj": "attentions.1.deformable_attention.value_proj",
    "cross_attn.output_proj": "attentions.1.output_proj",
    "ffn.0": "ffns.0.layers.0.0",
    "ffn.3": "ffns.0.layers.1",
    "norm1": "norms.0",
    "norm2": "norms.1",
    "norm3": "norms.2",
}
_SOURCE_PREFIXES = {
    "img_backbone": ("img_backbone", "backbone", ""),
    "pts_voxel_encoder": ("pts_voxel_encoder", "voxel_encoder", ""),
}


def branch_checkpoint(config, module_names):
    """A path selects matching tensors. Explicit prefixes default to strict."""
    if isinstance(config, (str, PathLike)):
        config = dict(checkpoint=config)
    if not config or config["checkpoint"] is None:
        return None
    explicit = "prefixes" in config
    prefixes = config["prefixes"] if explicit else dict.fromkeys(module_names)
    if not isinstance(prefixes, Mapping) or not prefixes or set(prefixes).difference(module_names):
        raise ValueError(f"Expected checkpoint targets from {module_names}, got {prefixes}")
    if explicit and not all(isinstance(p, str) for p in prefixes.values()):
        raise ValueError("Checkpoint prefixes must be strings.")
    return dict(
        checkpoint=str(config["checkpoint"]),
        prefixes=dict(prefixes),
        strict=config.get("strict", explicit),
    )


def _bevformer_view_keys(module):
    """Map compatible spatial and temporal BEVFormer-v1 encoder tensors."""
    keys = {}
    for i, layer in enumerate(module.layers):
        if layer.temporal:
            for part in (
                "sampling_offsets",
                "attention_weights",
                "value_proj",
                "output_proj",
            ):
                if part in ("sampling_offsets", "attention_weights") and (
                    layer.self_attn.heads,
                    layer.self_attn.points,
                ) != (8, 4):
                    continue
                for param in ("weight", "bias"):
                    keys[f"layers.{i}.self_attn.{part}.{param}"] = (
                        f"{_BEVFORMER_ENCODER}{i}.attentions.0.{part}.{param}"
                    )
        attn = layer.cross_attn
        # Upstream V1 uses 8 heads, 8 points per level and 4 height anchors.
        # Equal flattened shapes can otherwise represent different layouts.
        layout = (attn.heads, attn.points, module.reference_points.size(1))
        for target, source in _BEVFORMER_LAYERS.items():
            if target in ("cross_attn.offsets", "cross_attn.weights") and layout != (
                8,
                8,
                4,
            ):
                continue
            for param in ("weight", "bias"):
                keys[f"layers.{i}.{target}.{param}"] = f"{_BEVFORMER_ENCODER}{i}.{source}.{param}"
    return keys


def _source_keys(target, module, names, prefix, state, bevformer):
    if prefix is None and bevformer:
        if target == "view_transform":
            return _bevformer_view_keys(module)
        if target == "img_neck":
            # V1 FPN and GeneralizedLSSFPN use the same names at different
            # feature strides. Even a matching 3x3 kernel is ambiguous here.
            return {}
    candidates = _SOURCE_PREFIXES.get(target, (target,))
    for candidate in (prefix,) if prefix is not None else candidates:
        base = candidate.rstrip(".")
        base = f"{base}." if base else ""
        keys = {name: base + name for name in names}
        if isinstance(module, DLA34):
            keys = {name: key if key in state else base + module.imagenet_key(name) for name, key in keys.items()}
        elif isinstance(module, HardVFE) and not any(key in state for key in keys.values()):
            # CenterPoint-Pillar supplies the first VFE's pointwise linear layer and BN.
            keys = {name: base + name.replace("vfe_layers.0.", "pfn_layers.0.", 1) for name in names}
        if prefix is not None or any(k in state for k in keys.values()):
            return keys
    return {}


def read_branch_weights(model, checkpoint, prefixes, strict=True):
    """Select named, shape-compatible tensors before changing either branch."""
    saved = CheckpointLoader.load_checkpoint(checkpoint, map_location="cpu")
    state = saved.get("state_dict", saved)
    consume_prefix_in_state_dict_if_present(state, "module.")
    bevformer = any(k.startswith(_BEVFORMER_ENCODER) for k in state)
    selected = {}
    has_parameters = False
    for target, prefix in prefixes.items():
        module = getattr(model, target)
        current = module.state_dict()
        keys = _source_keys(target, module, current, prefix, state, bevformer)
        tensors = {}
        mismatches = []
        for name, expected in current.items():
            key = keys.get(name)
            if key not in state:
                # Older torchvision BatchNorm checkpoints omit this counter.
                if strict and not name.endswith(".num_batches_tracked"):
                    raise KeyError(f"{checkpoint} is missing {key or name} for {target}.{name}")
                continue
            value = state[key]
            shape = tuple(value.shape) if torch.is_tensor(value) else type(value).__name__
            expected_shape = tuple(expected.shape)
            if shape != expected_shape:
                detail = f"{key} has {shape}, expected {expected_shape}"
                if strict:
                    raise ValueError(f"{checkpoint}: {detail}")
                mismatches.append(detail)
                continue
            tensors[name] = value
        if tensors:
            selected[target] = tensors
            has_parameters = has_parameters or any(name in tensors for name, _ in module.named_parameters())
        message = f"Matched {len(tensors)}/{len(current)} tensors for {target} from {checkpoint}"
        if mismatches:
            message += f". Skipped {len(mismatches)} incompatible shapes: " + ", ".join(mismatches[:3])
        print_log(message, logger="current")
    if not has_parameters:
        raise ValueError(f"No matching parameters for {tuple(prefixes)} in {checkpoint}")
    return selected
