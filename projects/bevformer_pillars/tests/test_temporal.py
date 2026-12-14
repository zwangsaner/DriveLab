# Copyright (c) OpenMMLab. All rights reserved.
import json

import numpy as np
import pytest
import torch
from PIL import Image

from mmdet3d.structures import Det3DDataSample, LiDARInstance3DBoxes
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.fileio import dump
from mmengine.registry import DATASETS, MODELS
from mmengine.structures import InstanceData, PixelData
from projects.bevformer_pillars.datasets.nuscenes import SceneSequentialSampler
from projects.bevformer_pillars.datasets.transforms import CropMultiViewImages, FormatMultiViewImages, RandomImageFlip
from projects.bevformer_pillars.engine.task_runner import configure_task_data
from projects.bevformer_pillars.models.encoders.temporal_attention import (
    align_previous_bev,
)
from projects.bevformer_pillars.models.pretrained import read_branch_weights
from projects.bevformer_pillars.tests.helpers import (
    CONFIG_DIR,
    build_small_model,
    image_meta,
)


@pytest.fixture
def temporal_cfg():
    cfg = Config.fromfile(CONFIG_DIR / "bevformer_pillars_r50_nuscenes_temporal.py")
    cfg.model.occ_head.roi_xy = None
    return cfg


@pytest.fixture
def legacy_temporal_cfg(temporal_cfg):
    temporal_cfg.model.view_transform.type = (
        "projects.bevformer_pillars.models.encoders.view_transform.TemporalBEVFormer"
    )
    temporal_cfg.model.history_stride = 1
    temporal_cfg.model.perspective_head = None
    return temporal_cfg


def pose(angle=0, xy=(0, 0), scale=1, flip=False):
    c, s = np.cos(angle), np.sin(angle)
    matrix = np.eye(4)
    matrix[:2, :2] = np.array([[c, -s], [s, c]]) @ np.diag(
        [-scale if flip else scale, scale]
    )
    matrix[:2, 3] = xy
    return matrix


def frame(token, prev, timestamp, scene="one"):
    projection = np.array([[4, 0, 0, 12], [0, 4, 0, 8], [0, 0, 0, 1.0]])
    return dict(
        image_meta([projection, projection], 64, 96),
        token=token,
        prev_sample_token=prev,
        scene_token=scene,
        timestamp=timestamp,
        ego2global=pose(0.01 * timestamp, (5000 + 0.3 * timestamp, 4000)),
        lidar2ego=pose(-0.1, (0.3, -0.4)),
    )


@pytest.mark.parametrize("pose_key", ["lidar2ego", "bev2ego"])
def test_metric_warp_uses_both_poses_and_augmentations(pose_key):
    nx, ny = 7, 5
    bounds = [-3.5, -2.0, -5, 3.5, 8.0, 3]
    x, y = torch.meshgrid(torch.arange(nx) + 0.5, torch.arange(ny) + 0.5, indexing="xy")
    ref = torch.stack((x / nx, y / ny), -1).reshape(-1, 2)
    metric = np.stack((x.numpy() - 3.5, 2 * y.numpy() - 2.0), -1)
    bev = torch.tensor(metric).permute(2, 1, 0)[None]
    prev, current = frame("a", "", 0), frame("b", "a", 1)
    prev["lidar_aug_matrix"] = pose(0.3, (0.6, 0.4), 1.1, True)
    current["lidar_aug_matrix"] = pose(-0.25, (-0.3, 0.5), 0.9)
    if pose_key == "bev2ego":
        prev["bev_frame"] = current["bev_frame"] = "ego"
        current[pose_key] = pose(-0.21, (0.65, -0.1))
    prev[pose_key] = pose(0.17, (-0.6, 0.2))
    c, s = np.cos(0.18), np.sin(0.18)
    prev[pose_key][:3, :3] = prev[pose_key][:3, :3] @ [
        [1, 0, 0],
        [0, c, -s],
        [0, s, c],
    ]
    prev[pose_key][2, 3] = 1.8
    current["lidar_aug_matrix"][2, 3] = 0.4
    p = np.c_[metric.reshape(-1, 2), np.zeros(nx * ny), np.ones(nx * ny)].T
    world = (
        current["ego2global"]
        @ current[pose_key]
        @ np.linalg.solve(current["lidar_aug_matrix"], p)
    )
    expected = (
        prev["lidar_aug_matrix"]
        @ np.linalg.solve(prev[pose_key], np.linalg.solve(prev["ego2global"], world))
    )[:2].T
    valid = ((expected >= [-3.5, -2.0]) & (expected < [3.5, 8.0])).all(1)
    aligned, mask = align_previous_bev(bev, [prev], [current], ref, (nx, ny), bounds)
    assert valid.any() and not valid.all()
    np.testing.assert_array_equal(mask[0, :, 0], valid)
    # Border padding extends the nearest cell centre up to the physical boundary.
    np.testing.assert_allclose(
        aligned[0, valid], expected[valid].clip([-3, -1], [3, 7]), atol=2e-5
    )


def test_mixed_history_attention_is_sample_local(legacy_temporal_cfg):
    cfg = dict(
        legacy_temporal_cfg.model.view_transform,
        bev_shape=(7, 5),
        embed_dims=32,
        num_cameras=2,
        num_layers=2,
        ffn_channels=64,
        dropout=0.0,
    )
    encoder = MODELS.build(cfg).eval()
    meta = [frame("b", "a", 1), frame("first", "", 0)]
    features = torch.randn(2, 2, 32, 5, 7)
    prev = torch.randn(2, 32, 7, 5, requires_grad=True)
    cold = encoder(features, meta, (64, 96))
    output = encoder(features, meta, (64, 96), prev, [frame("a", "", 0), None])
    assert not torch.allclose(output[0], cold[0])
    torch.testing.assert_close(output[1], cold[1])
    alone = encoder(features[:1], meta[:1], (64, 96), prev[:1], [frame("a", "", 0)])
    torch.testing.assert_close(alone[0], output[0], atol=2e-5, rtol=2e-5)
    output[:, 0].square().mean().backward()
    assert prev.grad[0].abs().sum() > 0 and prev.grad[1].count_nonzero() == 0
    far = frame("a", "", 0)
    far["ego2global"] = pose(0, (100000, 100000))
    torch.testing.assert_close(
        encoder(features[:1], meta[:1], (64, 96), prev[:1], [far])[0],
        cold[0],
        atol=2e-5,
        rtol=2e-5,
    )


@pytest.mark.parametrize("lag", (1, 4))
def test_temporal_dataset_pairs_and_scene_sampler(temporal_cfg, tmp_path, monkeypatch, lag):
    cfg = temporal_cfg
    cfg.model.bbox_head = cfg.model.map_head = None
    cfg = configure_task_data(cfg)
    leaf = cfg.train_dataloader.dataset
    assert leaf.with_det_annotations is False and leaf.filter_empty_gt is False
    frames = [
        (f"a{lag}", "a", f"a{lag - 1}", lag + 1),
        ("b0", "b", "", 1),
        ("a0", "a", "", 1),
        ("b1", "b", "b0", 2),
        *((f"a{i}", "a", f"a{i - 1}", i + 1) for i in range(1, lag)),
    ]
    rows, links = [], []
    for i, (token, scene, prev, ts) in enumerate(frames):
        path = tmp_path / f"{token}.png"
        Image.new("RGB", (100, 64), (20 + i * 20, 60, 80)).save(path)
        sensor = dict(
            img_path=path.name,
            cam2img=np.eye(3),
            lidar2cam=pose(0, (-0.2 * ts, 0)),
            cam2ego=np.eye(4),
        )
        rows.append(
            dict(
                token=token,
                timestamp=ts,
                sample_idx=i,
                ego2global=pose(0, (ts, 0)),
                lidar_points=dict(
                    lidar_path="key.bin", lidar2ego=np.eye(4), num_pts_feats=5
                ),
                images=dict(cam=sensor),
            )
        )
        links.append(dict(token=token, scene_token=scene, prev=prev))
    (tmp_path / "v1.0-trainval").mkdir()
    (tmp_path / "v1.0-trainval/sample.json").write_text(json.dumps(links))
    dump(
        dict(metainfo=dict(categories={"car": 0}), data_list=rows),
        tmp_path / "samples.pkl",
    )
    camera = [
        dict(cfg.test_pipeline[0], cameras=("cam",)),
        dict(type=CropMultiViewImages, size=(96, 64)),
    ]
    packer = dict(cfg.test_pipeline[-1], keys=["img"])
    history_packer = dict(cfg.history_pipeline[-1])
    key_ego = cfg.to_key_ego
    dataset = DATASETS.build(
        dict(
            leaf,
            data_root=str(tmp_path),
            ann_file="samples.pkl",
            data_prefix=dict(pts="", cam=""),
            pipeline=[*camera, dict(type=FormatMultiViewImages), key_ego, packer],
            history_pipeline=[
                *camera,
                dict(type=RandomImageFlip, prob=1),
                dict(type=FormatMultiViewImages),
                key_ego,
                history_packer,
            ],
            history_stride=lag,
        )
    )
    reads = []
    get_data_info = dataset.get_data_info

    def record_read(index):
        reads.append(index)
        return get_data_info(index)

    monkeypatch.setattr(dataset, "get_data_info", record_read)
    samples = [dataset[i] for i in (2, 0)]
    assert reads == [2, 0]
    assert samples[0]["inputs"]["prev_img"] is None
    prior = samples[1]["data_samples"].prev_camera_meta
    assert (prior["scene_token"], prior["token"], prior["timestamp"]) == ("a", "a0", 1)
    assert prior["img_aug_matrix"][0, 0, 0] < 0
    current = samples[1]["data_samples"]
    assert current.prev_sample_token == f"a{lag - 1}"
    if lag != 1:
        assert current.history_sample_token == "a0"
        assert dataset[3]["inputs"]["prev_img"] is None
    assert prior["bev_reference_sensor"] == current.bev_reference_sensor == "LIDAR_TOP"
    np.testing.assert_array_equal(prior["bev2ego"], np.eye(4))
    np.testing.assert_array_equal(current.bev2ego, np.eye(4))
    np.testing.assert_allclose(prior["ego2global"], pose(0, (1, 0)))
    np.testing.assert_allclose(current.ego2global, pose(0, (lag + 1, 0)))
    np.testing.assert_allclose(prior["ego2img"][0], pose(0, (-0.2, 0))[:3])
    np.testing.assert_allclose(current.ego2img[0], pose(0, (-0.2 * (lag + 1), 0))[:3])
    assert current.img_aug_matrix[0, 0, 0] > 0
    batch = MODELS.build(cfg.model.data_preprocessor)(
        pseudo_collate(samples), training=True
    )
    assert batch["inputs"]["prev_indices"] == [1]
    # Both the first anchor and the later anchor's history read the same uniform image.
    torch.testing.assert_close(
        batch["inputs"]["prev_imgs"][0], batch["inputs"]["imgs"][0]
    )
    for rank, indices in enumerate(([2, *range(4, len(frames)), 0], [1, 3])):
        monkeypatch.setattr(
            "projects.bevformer_pillars.datasets.nuscenes.get_dist_info",
            lambda: (rank, 2),
        )
        assert list(SceneSequentialSampler(dataset)) == indices


def test_stream_matches_explicit_encoding_and_resets(legacy_temporal_cfg):
    model = build_small_model(legacy_temporal_cfg, 12, 8).eval()
    imgs = torch.randn(4, 2, 3, 64, 96)
    metas = [
        frame("a", "", 0),
        frame("b", "a", 1),
        frame("c", "b", 2),
        frame("s", "", 3, scene="other"),
    ]
    pts = torch.tensor([[1.0, 1.0, 0.0, 0.5, 0.0]])
    calls = []
    handle = model.view_transform.register_forward_hook(
        lambda mod, args, out: calls.append(out.detach().clone())
    )

    def predict(indices, selected=None):
        samples = [
            Det3DDataSample(metainfo=m)
            for m in (selected or [metas[i] for i in indices])
        ]
        return model(
            dict(imgs=imgs[indices], points=[pts] * len(indices)),
            samples,
            mode="predict",
        )

    with torch.no_grad():
        predict([0, 1, 3])
        first, second, other = calls.copy()
        assert not model._prev_frames["one"][-1][1].requires_grad
        predict([2])
        third = calls[-1]
        handle.remove()
        f = model._image_features(imgs)

        def encode(i, prev=None, pm=None):
            return model.view_transform(f[i : i + 1], [metas[i]], (64, 96), prev, pm)

        torch.testing.assert_close(first, encode(0))
        torch.testing.assert_close(second, encode(1, first, [metas[0]]))
        torch.testing.assert_close(third, encode(2, second, [metas[1]]))
        torch.testing.assert_close(other, encode(3))
        assert not torch.allclose(second, encode(1))
        model.reset_history()
        sample = Det3DDataSample(metainfo=dict(metas[1], prev_camera_meta=metas[0]))
        model(
            dict(imgs=imgs[1:2], points=[pts], prev_imgs=imgs[:1], prev_indices=[0]),
            [sample],
            mode="predict",
        )
        torch.testing.assert_close(model._prev_frames["one"][-1][1], second)
        # Previous key absent, time reversed, and scene start all use the cold path.
        for changed in (
            dict(metas[1], prev_sample_token="missing"),
            dict(metas[1], timestamp=-1),
            dict(metas[1], scene_token="new"),
            dict(metas[1], prev_sample_token=""),
        ):
            model.reset_history()
            predict([0])
            predict([1], [changed])
            torch.testing.assert_close(
                model._prev_frames[changed["scene_token"]][-1][1], encode(1)
            )
        model.train()
        assert not model._prev_frames


def test_temporal_v2_fuses_sampled_raw_bev(temporal_cfg):
    model = build_small_model(temporal_cfg, 12, 8).eval()
    encoder = model.view_transform
    stride = 4
    assert model.history_stride == stride
    imgs = torch.randn(stride + 2, 2, 3, 64, 96)
    metas = [frame(str(i), str(i - 1) if i else "", i) for i in range(len(imgs))]
    for i, meta in enumerate(metas):
        meta["history_sample_token"] = str(i - stride) if i >= stride else ""
    points = torch.tensor([[1.0, 1.0, 0.0, 0.5, 0.0]])
    with torch.no_grad():
        image_features = model._image_features(imgs)
        reference = encoder(image_features[:1], metas[:1], (64, 96))
        fused, current = encoder(
            image_features[stride:stride+1], metas[stride:stride+1], (64, 96), reference, metas[:1], return_memory=True,
        )
        torch.testing.assert_close(fused, current, rtol=0, atol=0)
        encoder.history_fusion[-1].weight.fill_(0.001)
        calls = []
        hook = encoder.register_forward_hook(lambda _, __, output: calls.append(output))
        samples = [
            Det3DDataSample(metainfo=dict(meta, prev_camera_meta=metas[i - stride]) if i >= stride else meta)
            for i, meta in enumerate(metas)
        ]
        model.predict(
            dict(
                imgs=imgs, points=[points] * len(imgs),
                prev_imgs=imgs[:-stride], prev_indices=list(range(stride, len(imgs))),
            ),
            samples,
        )
        assert len(calls) == len(imgs)
        assert len(model._prev_frames["one"]) == stride
        gap = frame("7", "6", 7)
        gap["history_sample_token"] = "3"
        model.predict(dict(imgs=imgs[:1], points=[points]), [Det3DDataSample(metainfo=gap)])
        hook.remove()

        for fused, raw in calls[:stride] + calls[-1:]:
            torch.testing.assert_close(fused, raw, rtol=0, atol=0)
        for i in range(stride, len(metas)):
            j = i - stride
            fused, raw = calls[i]
            assert not torch.allclose(fused, raw)
            explicit = encoder(image_features[i:i+1], [metas[i]], (64, 96), calls[j][1], [metas[j]])
            torch.testing.assert_close(fused, explicit, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(calls[stride][1], current, atol=2e-5, rtol=2e-5)
        assert len(model._prev_frames["one"]) == 1

    encoder.train()
    hook = encoder.history_fusion.register_forward_hook(lambda *_: pytest.fail("Fusion ran without history"))
    no_history = encoder(image_features[1:2], metas[1:2], (64, 96))
    hook.remove()
    no_history.mean().backward()
    assert all(p.grad is not None and p.grad.eq(0).all() for p in encoder.history_fusion.parameters())


def test_temporal_joint_loss_detaches_history_and_trains_current(temporal_cfg):
    model = build_small_model(temporal_cfg, 12, 8).train()
    samples = []
    for i, meta in enumerate([frame("s", "", 0, "second"), frame("e", "d", 4)]):
        if i:
            meta["history_sample_token"] = "a"
            meta["prev_camera_meta"] = frame("a", "", 0)
        sample = Det3DDataSample(metainfo=meta)
        sample.gt_instances_3d = InstanceData(
            bboxes_3d=LiDARInstance3DBoxes(
                torch.tensor([[2.0, 1.0, -1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]]),
                box_dim=9,
            ),
            labels_3d=torch.tensor([0]),
        )
        sample.gt_map_vectors = InstanceData(
            points=torch.tensor([[[0.5, 1.0], [1.0, 1.0], [1.5, 1.0], [2.0, 1.0]]]),
            labels=torch.tensor([0]),
            closed=torch.tensor([False]),
        )
        sample.gt_map_mask = PixelData(data=torch.zeros(1, 8, 12))
        sample.gt_occ_semantics = torch.full((72, 48, 16), 17, dtype=torch.uint8)
        samples.append(sample)
    previous = torch.randn(1, 2, 3, 64, 96, requires_grad=True)
    images = torch.randn(2, 2, 3, 64, 96, requires_grad=True)
    stem_norm = model.img_backbone.bn1
    before = int(stem_norm.num_batches_tracked)
    losses = model(
        dict(
            imgs=images,
            prev_imgs=previous,
            prev_indices=[1],
            points=[torch.tensor([[1.0, 1.0, 0.0, 0.5, 0.0]])] * 2,
        ),
        samples,
        mode="loss",
    )
    sum(v for k, v in losses.items() if "loss" in k).backward()
    assert previous.grad is None and images.grad.abs().sum() > 0
    assert (
        stem_norm.training
        and int(stem_norm.num_batches_tracked) == before + 1
    )
    layer = model.view_transform.layers[0]
    for component in (
        model.view_transform.history_fusion[-1],
        layer.cross_attn.offsets,
        model.perspective_head.box_regression,
        model.bbox_head.heatmap_head,
        model.map_head.seg,
        model.occ_head.predictor,
    ):
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
            for p in component.parameters()
        )
    assert not model._prev_frames


def test_temporal_pretrained_mapping_and_config_roundtrip(legacy_temporal_cfg, tmp_path):
    path = tmp_path / "run.py"
    legacy_temporal_cfg.dump(path)
    cfg = Config.fromfile(path)
    model = build_small_model(cfg, 12, 8)
    attn = model.view_transform.layers[0].self_attn
    checkpoint = tmp_path / "upstream.pth"
    torch.save(
        {
            "state_dict": {
                "pts_bbox_head.transformer.encoder.layers.0.attentions.0."
                + k: torch.full_like(v, 3)
                for k, v in attn.state_dict().items()
            }
        },
        checkpoint,
    )
    mapped = read_branch_weights(
        model, str(checkpoint), {"view_transform": None}, strict=False
    )["view_transform"]
    assert set(mapped) == {"layers.0.self_attn." + k for k in attn.state_dict()}
    cfg.model.view_transform.num_heads = 16
    other = build_small_model(cfg, 12, 8)
    mapped = read_branch_weights(
        other, str(checkpoint), {"view_transform": None}, strict=False
    )["view_transform"]
    assert set(mapped) == {
        "layers.0.self_attn." + k
        for k in (
            "value_proj.weight",
            "value_proj.bias",
            "output_proj.weight",
            "output_proj.bias",
        )
    }
