# Copyright (c) OpenMMLab. All rights reserved.
from copy import deepcopy

import pytest
import torch

from projects.bevformer_pillars.tests.helpers import build_small_model


def marked_weights(module, prefix, value):
    # Expanded tensors keep the synthetic checkpoint small on disk.
    return {
        prefix + key: tensor.new_full((), value).expand_as(tensor)
        for key, tensor in module.state_dict().items()
    }


@pytest.mark.parametrize(
    "camera,lidar", [(True, False), (False, True), (True, True), (False, False)]
)
def test_independent_pretrained_branches(cfg, tmp_path, camera, lidar):
    config = deepcopy(cfg)
    cam_path, lidar_path = tmp_path / "camera.pth", tmp_path / "lidar.pth"
    config.model.camera_pretrained = str(cam_path) if camera else None
    config.model.lidar_pretrained = dict(
        checkpoint=str(lidar_path) if lidar else None,
        prefixes=dict(
            pts_voxel_encoder="voxel_encoder", pillar_downsample="downsample"
        ),
    )
    # A camera transfer must also work offline with a stale ImageNet fallback.
    fallback = dict(type="Pretrained", checkpoint=str(tmp_path / "absent"))
    model = build_small_model(config, 12, 8, fallback if camera else None)
    shared = model.fusion_layer[0].weight.detach().clone()
    cam_targets = ("img_backbone", "img_neck", "view_transform")
    lidar_targets = ("pts_voxel_encoder", "pillar_downsample")
    if camera:
        cam_state = {"module.fusion_layer.0.weight": torch.zeros_like(shared)}
        for name in cam_targets:
            cam_state.update(marked_weights(getattr(model, name), f"module.{name}.", 7))
        torch.save(dict(state_dict=cam_state), cam_path)
    stem = model.img_backbone.conv1
    if lidar:
        pts_state = marked_weights(model.pts_voxel_encoder, "voxel_encoder.", 9)
        pts_state.update(marked_weights(model.pillar_downsample, "downsample.", 9))
        pts_state["img_backbone.conv1.weight"] = torch.zeros_like(stem.weight)
        torch.save(pts_state, lidar_path)

    model.init_weights()
    for targets, marker, enabled in [
        (cam_targets, 7, camera),
        (lidar_targets, 9, lidar),
    ]:
        for name in targets:
            params = getattr(model, name).state_dict().values()
            assert all(torch.all(p == marker) for p in params) == enabled
    torch.testing.assert_close(model.fusion_layer[0].weight, shared)
    # Re-entering init_weights must preserve later fine-tuning or restoration.
    with torch.no_grad():
        stem.weight.fill_(0.25)
    model.init_weights()
    assert stem.weight.eq(0.25).all()


def test_invalid_branch_checkpoint_can_be_corrected(cfg, tmp_path):
    config = deepcopy(cfg)
    cam_path, pts_path = tmp_path / "cam.pth", tmp_path / "pts.pth"
    config.model.camera_pretrained = dict(
        checkpoint=str(cam_path), prefixes=dict(view_transform="")
    )
    config.model.lidar_pretrained = dict(
        checkpoint=str(pts_path), prefixes=dict(pts_voxel_encoder="pts_voxel_encoder")
    )
    model = build_small_model(config, 12, 8)
    before = model.view_transform.query.weight.detach().clone()
    torch.save(marked_weights(model.view_transform, "", 3), cam_path)
    pts = marked_weights(model.pts_voxel_encoder, "pts_voxel_encoder.", 5)
    key = "pts_voxel_encoder.vfe_layers.0.linear.weight"
    good = pts.pop(key)
    torch.save(pts, pts_path)
    with pytest.raises(KeyError, match=key):
        model.init_weights()
    pts[key] = torch.zeros(64, 10)
    torch.save(pts, pts_path)
    with pytest.raises(ValueError, match="expected .*64, 11"):
        model.init_weights()
    assert not model.is_init
    torch.testing.assert_close(model.view_transform.query.weight, before)
    pts[key] = good
    torch.save(pts, pts_path)
    model.init_weights()
    assert model.view_transform.query.weight.eq(3).all()
    assert model.pts_voxel_encoder.vfe_layers[0].linear.weight.eq(5).all()

    config.model.lidar_pretrained.prefixes = dict(fusion_layer="fusion_layer")
    with pytest.raises(ValueError, match="fusion_layer"):
        build_small_model(config, 12, 8)


def test_matching_bevformer_and_pointpillars(cfg, tmp_path, monkeypatch):
    config = deepcopy(cfg)
    cam_path, pts_path = tmp_path / "bevformer.pth", tmp_path / "pillar.pth"
    config.merge_from_dict({"model.camera_pretrained.checkpoint": str(cam_path)})
    config.model.lidar_pretrained = str(pts_path)
    fallback = tmp_path / "resnet50.pth"
    model = build_small_model(
        config, 12, 8, dict(type="Pretrained", checkpoint=str(fallback))
    )
    torch.save(marked_weights(model.img_backbone, "", 3), fallback)
    stem, stem_norm = model.img_backbone.conv1, model.img_backbone.bn1
    layer = model.view_transform.layers[0]
    vfe, second_vfe = model.pts_voxel_encoder.vfe_layers
    vfe_linear = vfe.linear.weight.detach().clone()
    second_vfe_linear = second_vfe.linear.weight.detach().clone()
    prefix = "module.pts_bbox_head.transformer.encoder.layers.0."
    spatial = "attentions.1.deformable_attention."
    cam = {
        "module.img_backbone.conv1.weight": torch.full_like(stem.weight, 4),
        prefix + spatial + "sampling_offsets.bias": torch.full_like(
            layer.cross_attn.offsets.bias, 5
        ),
        prefix + spatial + "attention_weights.weight": torch.full_like(
            layer.cross_attn.weights.weight, 6
        ),
        prefix + spatial + "value_proj.bias": torch.full_like(
            layer.cross_attn.value_proj.bias, 7
        ),
        prefix + "attentions.1.output_proj.weight": torch.full_like(
            layer.cross_attn.output_proj.weight, 8
        ),
        prefix + "ffns.0.layers.0.0.weight": torch.full_like(layer.ffn[0].weight, 9),
        prefix + "ffns.0.layers.1.bias": torch.full_like(layer.ffn[3].bias, 9),
        prefix + "norms.1.weight": torch.full_like(layer.norm2.weight, 10),
    }
    # Each decoy has exactly the target shape but belongs to a different
    # temporal operator, geometry, pyramid level or shared component.
    decoys = {
        prefix + "attentions.0.value_proj.weight": (layer.self_attn.value_proj.weight),
        "module.pts_bbox_head.transformer.cams_embeds": (
            model.view_transform.camera_embed.weight
        ),
        "module.pts_bbox_head.bev_embedding.weight": (
            model.view_transform.query.weight
        ),
        "module.img_neck.fpn_convs.0.conv.weight": (
            model.img_neck.fpn_convs[0].conv.weight
        ),
        "module.fusion_layer.0.weight": model.fusion_layer[0].weight,
    }
    cam.update({k: torch.full_like(p, 42) for k, p in decoys.items()})
    torch.save(dict(state_dict=cam), cam_path)
    pts = marked_weights(vfe, "voxel_encoder.pfn_layers.0.", 11)
    pts["voxel_encoder.pfn_layers.0.linear.weight"] = torch.ones(64, 10)
    pts["img_backbone.bn1.bias"] = torch.zeros_like(stem_norm.bias)
    torch.save(pts, pts_path)
    messages = []
    monkeypatch.setattr(
        "projects.bevformer_pillars.models.pretrained.print_log",
        lambda msg, **kw: messages.append(msg),
    )

    model.init_weights()
    for tensor, value in [
        (stem_norm.bias, 3),
        (stem.weight, 4),  # The BEVFormer-tiny ResNet stem overrides the ImageNet fallback.
        (model.img_backbone.layer3[0].bn1.weight, 3),
        (layer.cross_attn.offsets.bias, 5),
        (layer.cross_attn.weights.weight, 6),
        (layer.cross_attn.value_proj.bias, 7),
        (layer.cross_attn.output_proj.weight, 8),
        (layer.ffn[0].weight, 9),
        (layer.ffn[3].bias, 9),
        (layer.norm2.weight, 10),
        (vfe.norm.weight, 11),
        (vfe.norm.running_var, 11),
    ]:
        assert tensor.eq(value).all()
    assert all(not p.eq(42).all() for p in decoys.values())
    torch.testing.assert_close(vfe.linear.weight, vfe_linear)
    torch.testing.assert_close(second_vfe.linear.weight, second_vfe_linear)
    assert any(
        "5/12 tensors for pts_voxel_encoder" in msg
        and "(64, 10), expected (64, 11)" in msg
        for msg in messages
    )


def test_matching_requires_a_parameter_and_can_retry(cfg, tmp_path):
    config = deepcopy(cfg)
    config.model.camera_pretrained = None
    path = tmp_path / "pillar.pth"
    config.model.lidar_pretrained = dict(
        checkpoint=str(path), prefixes=dict(pts_voxel_encoder="custom"), strict=False
    )
    model = build_small_model(config, 12, 8)
    prefix = "custom.pfn_layers.0."
    pts = {
        prefix + "norm.num_batches_tracked": torch.tensor(17),
        prefix + "linear.weight": torch.ones(64, 10),
        "unrelated.linear.weight": torch.ones(64, 11),
    }
    torch.save(pts, path)
    with pytest.raises(ValueError, match="No matching parameters"):
        model.init_weights()
    assert not model.is_init
    pts[prefix + "linear.weight"] = torch.full((64, 11), 3.0)
    torch.save(pts, path)
    model.init_weights()
    vfe = model.pts_voxel_encoder.vfe_layers[0]
    assert vfe.linear.weight.eq(3).all()
    assert vfe.norm.num_batches_tracked.item() == 17


def test_bevformer_sampling_layout(cfg, tmp_path):
    config = deepcopy(cfg)
    config.model.lidar_pretrained = None
    path = tmp_path / "encoder.pth"
    config.model.camera_pretrained = str(path)
    # Both layouts have 64 flattened samples. Their head/point axes differ.
    config.model.view_transform.update(num_heads=16, num_points=4)
    model = build_small_model(config, 12, 8)
    layer = model.view_transform.layers[0]
    offsets = layer.cross_attn.offsets.bias.detach().clone()
    prefix = "pts_bbox_head.transformer.encoder.layers.0."
    torch.save(
        {
            prefix
            + "attentions.1.deformable_attention.sampling_offsets.bias": torch.full_like(
                offsets, 17
            ),
            prefix + "norms.0.bias": torch.full_like(layer.norm1.bias, 11),
        },
        path,
    )
    model.init_weights()
    torch.testing.assert_close(layer.cross_attn.offsets.bias, offsets)
    assert layer.norm1.bias.eq(11).all()
