"""Measure camera query coverage and optional supervision on nuScenes mini."""

import argparse
from pathlib import Path

import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import TRANSFORMS
from nuscenes import NuScenes
from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.utils.splits import mini_train, mini_val, val
from pyquaternion import Quaternion
from scipy.cluster.vq import kmeans2
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import qmc

from projects.sparse_camera.datasets.transforms import LoadCroppedMultiViewImages
from projects.sparse_camera.geometry.projection import project_reference_points
from projects.sparse_camera.models.heads.sparse_camera import box_seeds
from projects.sparse_camera.models.heads.sparse_depth_head import sparse_depth_targets

CONFIG_DIR = Path(__file__).parents[1] / "configs"


def _pose(record):
    matrix = Quaternion(record["rotation"]).transformation_matrix
    matrix[:3, 3] = record["translation"]
    return matrix


def _camera_meta(nusc, sample, ego_to_world, crop):
    projections, affines = [], []
    for name in crop.cameras:
        camera = nusc.get("sample_data", sample["data"][name])
        calibration = nusc.get("calibrated_sensor", camera["calibrated_sensor_token"])
        camera_to_world = _pose(nusc.get("ego_pose", camera["ego_pose_token"])) @ _pose(calibration)
        ego_to_camera = np.linalg.solve(camera_to_world, ego_to_world)
        projections.append(calibration["camera_intrinsic"] @ ego_to_camera[:3])
        scale = np.array(crop.resize_size) / [camera["width"], camera["height"]]
        affine = np.eye(4)
        affine[:2, :2] = np.diag(scale)
        affine[:2, 3] = (scale - 1) * 0.5 - crop.crop_box[:2]
        affines.append(affine)
    left, top, right, bottom = crop.crop_box
    return dict(
        bev_frame="ego",
        ego2img=projections,
        lidar_aug_matrix=np.eye(4),
        img_aug_matrix=affines,
        view_shapes=[(bottom - top, right - left)] * len(projections),
    )


def _box_points(nusc, sample, ego_to_world, cfg):
    """Gravity centre and six face centres of each upright box in key ego."""
    bounds = np.asarray(cfg.point_cloud_range)
    world_to_ego = np.linalg.inv(ego_to_world)
    points = []
    for token in sample["anns"]:
        ann = nusc.get("sample_annotation", token)
        if category_to_detection_name(ann["category_name"]) not in cfg.class_names:
            continue
        if ann["num_lidar_pts"] + ann["num_radar_pts"] == 0:
            continue  # Matches use_valid_flag=True in the training dataset.
        box = world_to_ego @ _pose(ann)
        centre = box[:3, 3]
        if not ((centre >= bounds[:3]) & (centre < bounds[3:])).all():
            continue
        x, y = box[:2, 0] / np.linalg.norm(box[:2, 0])
        width, length, height = ann["size"]
        axes = np.array([[x, y, 0], [-y, x, 0], [0, 0, 1]]) * np.array([length, width, height])[:, None] / 2
        points.append(np.vstack((centre, centre + axes, centre - axes)))
    return np.asarray(points).reshape(-1, 7, 3)


def _depth_cells(nusc, reference, meta):
    scan = np.fromfile(nusc.get_sample_data_path(reference["token"]), dtype=np.float32).reshape(-1, 5)
    pose = _pose(nusc.get("calibrated_sensor", reference["calibrated_sensor_token"]))
    scan[:, :3] = scan[:, :3] @ pose[:3, :3].T + pose[:3, 3]
    scan[:, 4] = 0  # Replace the ring index with the keyframe time lag.
    canvas = meta["view_shapes"][0]
    grid = tuple(size // 8 for size in canvas)
    depth = sparse_depth_targets([torch.from_numpy(scan)], [meta], canvas, grid)
    return depth.isfinite().sum().item(), depth.numel()


def _print_coverage(views):
    centres = views[:, 0]
    print(f"GT boxes: {len(views)}, centre in 0 / 1 / 2+ views: {np.bincount(centres.clip(max=2), minlength=3)}")
    print(f"Any fixed sample point in at least one view: {views.any(axis=1).sum()} / {len(views)}")


def _occupancy_seeds(axes):
    """Compare the same Sobol sequence under different ground allocations."""
    step = np.array([axis[1] - axis[0] for axis in axes])
    low = np.array([axis[0] for axis in axes]) - step / 2
    high = np.array([axis[-1] for axis in axes]) + step / 2
    unit = qmc.Sobol(d=3, scramble=True, seed=0).random_base2(12)
    offsets = np.vstack((np.zeros(3), np.eye(3), -np.eye(3))) * 0.8
    variants = ((512, "lift"), (1024, "uniform"), (1024, "half"), (1024, "lift"), (2048, "lift"), (4096, "half"))
    for count, mode in variants:
        centres = low + unit[:count] * (high - low)
        if mode == "half":
            centres[: count // 2, 2] = 0
        elif mode == "lift":
            centres[centres[:, 2] < -0.8, 2] = 0
        points = torch.ones((count, len(offsets), 4))
        points[..., :3] = torch.from_numpy(centres[:, None, :] + offsets)
        yield f"{count} {mode}", centres, points


def _seed_counts(centres, points, meta, xyz, labels, num_classes):
    """Count occupied centres near a seed that can sample at least one camera."""
    _, visible, _ = project_reference_points(points, [meta], meta["view_shapes"][0])
    usable = centres[visible[0].any(dim=(0, 2)).numpy()]
    distance, parent = cKDTree(usable).query(xyz)
    near = distance <= 1.5
    by_class = np.bincount(labels[near], minlength=num_classes)
    # Each frame and each parent form a separate group, regardless of scene.
    pairs = parent[near] * num_classes + labels[near]
    histogram = np.bincount(pairs, minlength=len(usable) * num_classes).reshape(-1, num_classes)
    types = np.count_nonzero(histogram, axis=1)
    return np.array([(distance <= 1).sum(), (types > 0).sum(), (types > 1).sum(), *by_class])


def _ground_reprojection(xyz, meta, *, fine_first=False):
    """Measure projection error on thin ground columns, without assuming map annotations."""
    if not len(xyz):
        return np.zeros(6, dtype=np.int64)
    # xyz is sorted by X, Y and then Z, as returned by np.nonzero.
    first = np.flatnonzero(np.r_[True, (np.diff(xyz[:, :2], axis=0) != 0).any(axis=1)])
    last = np.r_[first[1:], len(xyz)] - 1
    thin = xyz[last, 2] - xyz[first, 2] <= 0.4 + 1e-6
    mid = (xyz[first[thin]] + xyz[last[thin]]) / 2
    steps = (0.125, 0.25, 0.5, 1.0) if fine_first else (0.5, 1.0, 0.25, 0.125)
    candidates = torch.tensor([0.0] + [z for step in steps for z in (-step, step)])
    anchors = torch.ones((len(mid), 1 + len(candidates), 4))
    anchors[..., :3] = torch.from_numpy(mid[:, None])
    anchors[:, 1:, 2] = candidates
    height, width = meta["view_shapes"][0]
    uv, visible, _ = project_reference_points(anchors, [meta], (height, width))
    pixels = (uv[..., 1:, :] - uv[..., :1, :]) * uv.new_tensor([width, height])
    usable = visible[..., 0]
    close = (pixels.square().sum(dim=-1) <= 4**2) & visible[..., 1:] & usable[..., None]
    hits = [close[..., :n].any(dim=-1).sum().item() for n in (1, 3, 5, 9)]
    return np.array([len(mid), usable.sum().item(), *hits])


def _print_sparse_support(shape, split, occupied_counts, expanded_counts):
    """Label-only spatial support proxy, independent of the trained point positions."""
    total = int(np.prod(shape))
    q95 = np.percentile(occupied_counts, 95)
    print(
        f"{split}: known occupied per frame, mean={np.mean(occupied_counts):.1f}, "
        f"P95={q95:.1f}, max={max(occupied_counts)}"
    )
    print(
        f"One 3x3x3 expansion of known occupied: mean={np.mean(expanded_counts) / total:.2%}, "
        f"P95={np.percentile(expanded_counts, 95) / total:.2%}"
    )


def _occupied_blocks(occupied, size=4):
    """Count aligned 3D blocks containing a known positive, including partial edge blocks."""
    x, y, z = np.nonzero(occupied)
    _, ny, nz = (np.asarray(occupied.shape) + size - 1) // size
    block_id = (x // size * ny + y // size) * nz + z // size
    return np.count_nonzero(np.bincount(block_id))


def _print_occupancy(nusc, root, metas, *, accuracy=False, mdc=False):
    cfg = Config.fromfile(CONFIG_DIR / "sparse_camera_r50_mdc610.py")
    cfg.occ_target.occ_root = root
    loader = TRANSFORMS.build(cfg.occ_target)
    classes = [name for name, _ in cfg.occ_class_groups]
    free = cfg.occ_evaluator.free_class
    groups = {
        "ground": ["drivable_surface", "sidewalk", "other_ground"],
        "traffic": ["motor_vehicle", "pedestrian", "two_wheeler", "traffic_obstacle"],
        "static": ["static_obstacle"],
    }
    group_ids = {name: [classes.index(key) for key in names] for name, names in groups.items()}
    counts = np.zeros(len(classes), dtype=np.int64)
    occupied_xy, occupied_xyz = [], []
    seeds = [] if accuracy or mdc else list(_occupancy_seeds(loader.axes))
    splits = ("mini_train", "mini_val")
    totals = {split: np.zeros_like(counts) for split in splits}
    stats = {split: np.zeros((len(seeds), 3 + len(classes)), dtype=np.int64) for split in splits}
    ground_stats = {split: np.zeros(6, dtype=np.int64) for split in splits}
    support = {split: [] for split in splits}
    blocks = {split: [] for split in splits}
    for sample in nusc.sample:
        scene = nusc.get("scene", sample["scene_token"])["name"]
        labels = loader.annotations(dict(scene_name=scene, token=sample["token"], bev2ego=np.eye(4))).numpy()
        valid = labels != 255
        counts += np.bincount(labels[valid], minlength=len(counts))
        occupied = valid & (labels != free)
        occupied_xy.append(occupied.any(axis=2).mean())
        occupied_xyz.append(occupied.mean())
        split = "mini_train" if scene in mini_train else "mini_val"
        if mdc:
            blocks[split].append(_occupied_blocks(occupied))
        elif accuracy:
            # Only a binary GT mask is expanded here. No model features or predictions.
            expanded = maximum_filter(occupied, size=3, mode="constant", cval=0)
            support[split].append((occupied.sum(), expanded.sum()))
        indices = np.nonzero(occupied)
        xyz = np.column_stack([axis[idx] for axis, idx in zip(loader.axes, indices)])
        categories = labels[indices]
        totals[split] += np.bincount(categories, minlength=len(classes))
        meta = metas[sample["token"]]
        ground_stats[split] += _ground_reprojection(xyz[np.isin(categories, group_ids["ground"])], meta, fine_first=mdc)
        for i, (_, centres, points) in enumerate(seeds):
            stats[split][i] += _seed_counts(centres, points, meta, xyz, categories, len(classes))
    total = len(nusc.sample) * np.prod(loader.shape)
    known_occupied = counts.sum() - counts[free]
    ground = counts[group_ids["ground"]].sum()
    print(f"PanoBench {loader.shape}, valid labels: {counts.sum()} / {total} ({counts.sum() / total:.2%})")
    print(f"Mean occupied fraction of the ROI: XYZ={np.mean(occupied_xyz):.2%}, XY columns={np.mean(occupied_xy):.2%}")
    print(f"Occupied fraction of valid voxels: {known_occupied / counts.sum():.2%}")
    print(f"Ground fraction of known occupied voxels: {ground / known_occupied:.2%}")
    for split in splits:
        denom = totals[split]
        columns, views, *hits = ground_stats[split]
        rates = " / ".join(f"{num / views:.2%}" for num in hits) if views else "n/a"
        print(
            f"{split}: {columns} ground columns, {views} in-frame projections, "
            f"within 4 px at 1 / 3 / 5 / 9 heights: {rates}"
        )
        if mdc:
            sizes = np.asarray(blocks[split])
            print(
                f"{split}: occupied 4x4x4 blocks mean={sizes.mean():.1f}, "
                f"P95={np.percentile(sizes, 95):.1f}, max={sizes.max()}, "
                f"frames above 2048 / 2560 slots: {(sizes > 2048).sum()} / {(sizes > 2560).sum()} of {len(sizes)}"
            )
            continue
        if accuracy:
            _print_sparse_support(loader.shape, split, *zip(*support[split]))
            continue
        print(f"{split}: {denom.sum()} known occupied voxels. Group coverage uses 1.5 m.")
        for (name, _, _), row in zip(seeds, stats[split]):
            close, used, mixed = row[:3]
            hits = row[3:]
            values = []
            for group, ids in group_ids.items():
                values.append(f"{group}={hits[ids].sum() / max(denom[ids].sum(), 1):.2%}")
            print(
                f"Q={name}, 1 m={close / denom.sum():.2%}, 1.5 m={hits.sum() / denom.sum():.2%}, "
                f"{', '.join(values)}, mixed={mixed / max(used, 1):.2%}"
            )


def _anchor_distances(anchors, frames, radius=2.0):
    """Measure both nearest-anchor distance and coverage with distinct anchors per frame."""
    nearest, covered = [], 0
    for xy in frames:
        distances = cdist(xy, anchors)
        nearest.append(distances.min(axis=1))
        outside = distances > radius
        row, col = linear_sum_assignment(outside)
        covered += np.count_nonzero(~outside[row, col])
    return np.concatenate(nearest), covered


def _initializations(train, bounds):
    low, high = np.array(bounds[:2]), np.array(bounds[3:5])
    x, y = np.indices((30, 20))
    for name, shift in (("uniform", 0), ("staggered", 0.25)):
        xy = np.stack((x + 0.5 + shift * (2 * (y % 2) - 1), y + 0.5), axis=-1)
        yield name, low + xy.reshape(-1, 2) * ((high - low) / [30, 20])
    for count in (200, 400, 512, 600, 640, 900):
        anchors, _ = kmeans2(train, count, iter=30, minit="++", rng=np.random.default_rng(0))
        yield "k-means", anchors


def _print_anchor_distances(train, val, bounds):
    print(f"XY centres for fitting: {len(train)}, held out: {sum(map(len, val))}")
    for name, anchors in _initializations(train, bounds):
        distances, covered = _anchor_distances(anchors, val)
        median, p90 = np.percentile(distances, [50, 90])
        print(
            f"{name} Q={len(anchors)}, median={median:.3f} m, P90={p90:.3f} m, "
            f"within 2 m={(distances <= 2).mean():.2%}, distinct={covered / len(distances):.2%}"
        )


def _print_mdc_seeds(frames):
    """Use mini scenes belonging to the full validation split for this comparison."""
    head = Config.fromfile(CONFIG_DIR / "sparse_camera_r50_mdc610.py").model.bbox_head
    print(f"MDC holdout: {len(frames)} frames, {sum(map(len,frames))} boxes")
    for count, focused in ((640, 0), (head.num_queries, 0), (head.num_queries, head.focus_queries)):
        seeds = box_seeds(count, head.point_cloud_range, focused, head.focus_xy).numpy()
        print(f"Q={count}, focused={focused}, distinct XY within 2 m")
        for low, high in ((-30, 80), (-30, 30), (30, 50), (50, 80)):
            selected = [p[(p[:, 0] >= low) & (p[:, 0] < high)] for p in frames]
            distance, covered = _anchor_distances(seeds, selected)
            if len(distance):
                print(f"  X [{low},{high}): {covered}/{len(distance)} = {covered / len(distance):.3%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", help="Directory containing v1.0-mini and maps")
    parser.add_argument("--with-depth", action="store_true", help="Count valid stride-8 depth targets on mini_train")
    parser.add_argument("--panobench-root", help="PanoBench vs_0.2 labels for ground projection and occupancy coverage")
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument(
        "--accuracy", action="store_true", help="Use 512x1408, inset box points and sparse voxel support"
    )
    profile.add_argument("--mdc", action="store_true", help="Use 256x704, inset box points and 4x4x4 occupancy blocks")
    args = parser.parse_args()
    nusc = NuScenes(version="v1.0-mini", dataroot=args.root, verbose=False)
    cfg = Config.fromfile(CONFIG_DIR / "_base_/nuscenes_data.py")
    crop_kwargs = {k: v for k, v in cfg.load_images.items() if k != "type"}
    if args.accuracy:
        crop_kwargs.update(resize_size=(1408, 792), crop_size=(1408, 512), keep_bottom=True)
    elif args.mdc:
        crop_kwargs.update(resize_size=(704, 396), crop_size=(704, 256), keep_bottom=True)
    crop = LoadCroppedMultiViewImages(**crop_kwargs)
    inset = args.accuracy or args.mdc
    print(f"Resize WH={crop.resize_size}, crop={crop.crop_box}, box sample scale={0.45 if inset else 0.5}")
    centres = {"mini_train": [], "mini_val": []}
    mdc_holdout = []
    views, depth_counts, metas = [], [], {}
    for sample in nusc.sample:
        scene = nusc.get("scene", sample["scene_token"])["name"]
        if scene not in mini_train and scene not in mini_val:
            continue
        split = "mini_train" if scene in mini_train else "mini_val"
        reference = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        ego_to_world = _pose(nusc.get("ego_pose", reference["ego_pose_token"]))
        meta = _camera_meta(nusc, sample, ego_to_world, crop)
        if args.panobench_root:
            metas[sample["token"]] = meta
        xyz = _box_points(nusc, sample, ego_to_world, cfg)
        if inset:
            xyz[:, 1:] = xyz[:, :1] + 0.9 * (xyz[:, 1:] - xyz[:, :1])
        centres[split].append(xyz[:, 0, :2])
        if args.mdc and scene in val:
            mdc_holdout.append(xyz[:, 0, :2])
        anchors = torch.ones((*xyz.shape[:2], 4))
        anchors[..., :3] = torch.from_numpy(xyz)
        _, visible, _ = project_reference_points(anchors, [meta], meta["view_shapes"][0])
        views.append(visible[0].sum(dim=0).numpy())
        if args.with_depth and split == "mini_train":
            depth_counts.append(_depth_cells(nusc, reference, meta))

    print(f"Frames: {len(views)}, maximum boxes per frame: {max(map(len, views))}")
    _print_coverage(np.concatenate(views))
    if mdc_holdout:
        _print_mdc_seeds(mdc_holdout)
    if depth_counts:
        observed, total = np.sum(depth_counts, axis=0)
        print(f"Training depth cells: {observed} / {total} ({observed / total:.2%}) over {len(depth_counts)} frames")
    if args.panobench_root:
        _print_occupancy(nusc, args.panobench_root, metas, accuracy=args.accuracy, mdc=args.mdc)
    _print_anchor_distances(np.concatenate(centres["mini_train"]), centres["mini_val"], cfg.point_cloud_range)


if __name__ == "__main__":
    main()
