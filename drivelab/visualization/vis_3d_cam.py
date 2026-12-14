"""Interactive 3D glTF (.glb) scenes with textured camera frustums and 6-camera 3D projection panels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from PIL import Image
from shapely.geometry import LineString, box

from .bev_vis import (
    _BG_COLOR,
    _SPINE_COLOR,
    _SUBTITLE_COLOR,
    _TITLE_COLOR,
    DEFAULT_BOX_COLOR,
    DETECTION_CLASSES,
    DETECTION_COLORS,
    MAP_CLASSES,
    MAP_COLORS,
    POINT_COLOR,
    _filter_boxes_in_roi,
    _hex_to_rgba,
    _save_or_encode,
    _scene_legend,
    _to_numpy,
    comparison_layers,
    resolve_occ_palette,
)
from .voxel_vis import BOX_EDGES, VOXEL_BOX_COLOR, metric_grid, render_voxel_pair, voxel_surface

DEFAULT_CAMERAS = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
)
# Standard cockpit surround layout: front row (FL, F, FR), rear row (BL, B, BR).
SURROUND_LAYOUT_ORDER = (
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
)

FRONT_BOX_EDGES = np.array([[4, 5], [5, 6], [6, 7], [7, 4], [4, 6], [5, 7]], dtype=np.int64)
BOX_TRIANGLES = np.array(
    [
        [0, 3, 7],
        [0, 7, 4],  # bottom
        [1, 5, 6],
        [1, 6, 2],  # top
        [4, 7, 6],
        [4, 6, 5],  # front (+x)
        [0, 1, 2],
        [0, 2, 3],  # rear (-x)
        [3, 2, 6],
        [3, 6, 7],  # left (+y)
        [0, 4, 5],
        [0, 5, 1],  # right (-y)
    ],
    dtype=np.int64,
)

_IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def voxel_faces(labels, valid, bounds, *, free_class=0):
    """Yield exterior quads and their class IDs on the native XYZ grid."""
    for batch in voxel_surface(labels, valid, bounds, free_class=free_class):
        yield batch.quads, batch.classes


def _infer_camera_names(metainfo, num_views: int):
    paths = metainfo.get("img_path") if isinstance(metainfo, dict) else None
    if isinstance(paths, (list, tuple)) and len(paths) == num_views:
        inferred = []
        for idx, p in enumerate(paths):
            text = str(p)
            matched = next((cam for cam in sorted(DEFAULT_CAMERAS, key=len, reverse=True) if cam in text), None)
            inferred.append(matched or (DEFAULT_CAMERAS[idx] if idx < len(DEFAULT_CAMERAS) else f"CAM_{idx}"))
        return tuple(inferred)
    if num_views == len(DEFAULT_CAMERAS):
        return DEFAULT_CAMERAS
    return tuple(f"CAM_{i}" for i in range(num_views))


def camera_pixel_projections(metainfo, image_hw=None):
    """Compute ``(projections [N, 3, 4], view_shapes [N, 2], camera_names)`` mapping augmented ego XYZ to pixel centres."""
    if not isinstance(metainfo, dict):
        return None
    raw_key = "ego2img" if metainfo.get("bev_frame") == "ego" and "ego2img" in metainfo else "lidar2img"
    if raw_key not in metainfo:
        return None
    raw = np.asarray(metainfo[raw_key], dtype=np.float64)[..., :3, :4]
    num_views = raw.shape[0]
    lidar_aug = np.asarray(metainfo.get("lidar_aug_matrix", np.eye(4)), dtype=np.float64)
    proj = raw @ np.linalg.inv(lidar_aug)
    img_aug = metainfo.get("img_aug_matrix")
    if img_aug is not None:
        aug = np.asarray(img_aug, dtype=np.float64)
        rows_uv = aug[..., :2, :2] @ proj[..., :2, :] + aug[..., :2, 3:4] * proj[..., 2:3, :]
        proj = np.concatenate((rows_uv, proj[..., 2:3, :]), axis=-2)

    if metainfo.get("view_shapes") is not None:
        shapes = np.asarray(metainfo["view_shapes"], dtype=np.int64)
    elif image_hw is not None:
        shapes = np.tile(np.asarray(image_hw, dtype=np.int64), (num_views, 1))
    elif metainfo.get("img_shape") is not None:
        shapes = np.tile(np.asarray(metainfo["img_shape"][:2], dtype=np.int64), (num_views, 1))
    else:
        return None
    return proj.astype(np.float64), shapes, _infer_camera_names(metainfo, num_views)


def _tensor_views_to_uint8_rgb(tensor):
    arr = _to_numpy(tensor)
    if arr is None or arr.ndim != 4:
        return None
    # Convert (N, 3, H, W) -> (N, H, W, 3) if channel-first.
    if arr.shape[1] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (0, 2, 3, 1))
    if arr.shape[-1] != 3:
        return None
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    arr_f = arr.astype(np.float32)
    # Detect ImageNet-normalized float tensors vs [0, 255] or [0, 1] floats.
    if arr_f.min() < -0.2 or arr_f.max() <= 6.0:
        if arr_f.min() >= 0.0 and arr_f.max() <= 1.05:
            arr_f = arr_f * 255.0
        else:
            arr_f = arr_f * _IMAGENET_STD + _IMAGENET_MEAN
    return np.clip(np.rint(arr_f), 0, 255).astype(np.uint8)


def extract_multiview_images(data_batch, index_in_batch: int = 0):
    """Extract ``[N_cam, H, W, 3]`` RGB ``uint8`` camera images for one sample from ``data_batch``."""
    if not isinstance(data_batch, dict):
        return None
    inputs = data_batch.get("inputs", data_batch)
    if not isinstance(inputs, dict):
        return None
    for key in ("img", "imgs"):
        if key not in inputs or inputs[key] is None:
            continue
        raw = inputs[key]
        item = None
        if isinstance(raw, (list, tuple)):
            if index_in_batch < len(raw):
                candidate = raw[index_in_batch]
                if isinstance(candidate, (list, tuple)):
                    # List of per-view HxWx3 arrays prior to packing
                    item = np.stack([_to_numpy(v) for v in candidate], axis=0)
                else:
                    item = candidate
        else:
            arr = _to_numpy(raw)
            if arr is not None:
                if arr.ndim == 5 and index_in_batch < len(arr):
                    item = arr[index_in_batch]
                elif arr.ndim == 4:
                    item = arr
        rgb = _tensor_views_to_uint8_rgb(item)
        if rgb is not None:
            return rgb
    return None


def _clip_and_project_segments_3d(segments_ego, proj_3x4, width: int, height: int, near_z: float = 0.25):
    """Clip ``(M, 2, 3)`` 3D segments against ``z_cam >= near_z`` and project into pixel space.

    Returns ``(projected_segments_2d, valid_mask)`` where ``projected_segments_2d`` has shape ``(K, 2, 2)``.
    """
    if segments_ego is None or len(segments_ego) == 0:
        return np.zeros((0, 2, 2), dtype=np.float32), np.zeros((0,), dtype=bool)
    segs = np.asarray(segments_ego, dtype=np.float64)
    ones = np.ones((*segs.shape[:2], 1), dtype=np.float64)
    hom = np.concatenate((segs, ones), axis=-1)  # (M, 2, 4)
    cam = np.einsum("ij,mkj->mki", proj_3x4, hom)  # (M, 2, 3) -> [u*z, v*z, z]
    z0, z1 = cam[:, 0, 2], cam[:, 1, 2]
    in0, in1 = z0 >= near_z, z1 >= near_z
    keep = in0 | in1
    if not keep.any():
        return np.zeros((0, 2, 2), dtype=np.float32), keep

    c = cam[keep].copy()
    i0, i1 = in0[keep], in1[keep]
    cross_0 = ~i0 & i1
    if cross_0.any():
        t = ((near_z - c[cross_0, 0, 2]) / (c[cross_0, 1, 2] - c[cross_0, 0, 2]))[:, None]
        c[cross_0, 0] = c[cross_0, 0] + t * (c[cross_0, 1] - c[cross_0, 0])
    cross_1 = i0 & ~i1
    if cross_1.any():
        t = ((near_z - c[cross_1, 1, 2]) / (c[cross_1, 0, 2] - c[cross_1, 1, 2]))[:, None]
        c[cross_1, 1] = c[cross_1, 1] + t * (c[cross_1, 0] - c[cross_1, 1])

    uv = c[..., :2] / np.maximum(c[..., 2:3], 1e-5)
    # Reject segments whose bounding box misses the image viewport completely.
    uv_min = uv.min(axis=1)
    uv_max = uv.max(axis=1)
    in_fov = (uv_max[:, 0] >= -2) & (uv_min[:, 0] <= width + 1) & (uv_max[:, 1] >= -2) & (uv_min[:, 1] <= height + 1)
    final_mask = np.zeros(len(segs), dtype=bool)
    final_mask[np.flatnonzero(keep)[in_fov]] = True
    return uv[in_fov].astype(np.float32), final_mask


def _draw_camera_overlay(
    axis,
    rgb_view,
    proj_3x4,
    view_hw,
    *,
    boxes=None,
    box_labels=None,
    vectors=None,
):
    h, w = int(view_hw[0]), int(view_hw[1])
    cropped = rgb_view[:h, :w]
    axis.imshow(cropped)
    axis.set_xlim(-0.5, w - 0.5)
    axis.set_ylim(h - 0.5, -0.5)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color(_SPINE_COLOR)
        spine.set_linewidth(0.8)

    # Project online vector map polylines on the ego ground plane.
    if vectors is not None and len(vectors) > 0:
        pts_xy = _to_numpy(vectors.points)  # (L, P, 2)
        v_labels = _to_numpy(vectors.labels).astype(int)
        # Densify polyline segments so near-camera clipping stays smooth.
        p0, p1 = pts_xy[:, :-1, :], pts_xy[:, 1:, :]
        segs_xy = np.stack((p0, p1), axis=2).reshape(-1, 2, 2)
        segs_xyz = np.pad(segs_xy, ((0, 0), (0, 0), (0, 1)))  # z = 0
        seg_cls = np.repeat(v_labels, pts_xy.shape[1] - 1)
        uv_segs, keep = _clip_and_project_segments_3d(segs_xyz, proj_3x4, w, h, near_z=0.3)
        if len(uv_segs):
            colors = [_hex_to_rgba(MAP_COLORS[c % len(MAP_COLORS)], 0.92) for c in seg_cls[keep]]
            axis.add_collection(LineCollection(uv_segs, colors=colors, linewidths=1.65, zorder=3))

    # Draw boxes above the map, highlighting the front face and heading.
    if boxes is not None and len(boxes) > 0:
        corners = _to_numpy(boxes.corners)  # (B, 8, 3)
        b_labels = _to_numpy(box_labels) if box_labels is not None else None
        all_edges = corners[:, BOX_EDGES]  # (B, 12, 2, 3)
        n_boxes = len(corners)
        box_hex = [
            DETECTION_COLORS[int(b_labels[i]) % len(DETECTION_COLORS)]
            if (b_labels is not None and i < len(b_labels) and int(b_labels[i]) >= 0)
            else DEFAULT_BOX_COLOR
            for i in range(n_boxes)
        ]
        uv_edges, keep_e = _clip_and_project_segments_3d(all_edges.reshape(-1, 2, 3), proj_3x4, w, h, near_z=0.25)
        if len(uv_edges):
            edge_box_ids = np.repeat(np.arange(n_boxes), len(BOX_EDGES))[keep_e]
            e_colors = [_hex_to_rgba(box_hex[i], 0.88) for i in edge_box_ids]
            axis.add_collection(LineCollection(uv_edges, colors=e_colors, linewidths=1.25, zorder=4))

        front_segs = corners[:, FRONT_BOX_EDGES]  # (B, 6, 2, 3)
        uv_front, keep_f = _clip_and_project_segments_3d(front_segs.reshape(-1, 2, 3), proj_3x4, w, h, near_z=0.25)
        if len(uv_front):
            f_box_ids = np.repeat(np.arange(n_boxes), len(FRONT_BOX_EDGES))[keep_f]
            f_colors = [_hex_to_rgba(box_hex[i], 0.98) for i in f_box_ids]
            axis.add_collection(LineCollection(uv_front, colors=f_colors, linewidths=1.9, zorder=5))


def render_camera_projections(
    *,
    images_rgb,
    metainfo,
    detection=None,
    vector_map=None,
    occupancy=None,
    score_thr: float = 0.25,
    header_meta: str = "",
    output_path=None,
):
    """Pair GT and prediction for each camera. Legacy occupancy inputs are ignored."""
    if detection is None and vector_map is None:
        return None
    rgb = _tensor_views_to_uint8_rgb(images_rgb)
    if rgb is None or len(rgb) == 0:
        return None
    calib = camera_pixel_projections(metainfo, image_hw=rgb.shape[1:3])
    if calib is None:
        return None
    projections, view_shapes, cam_names = calib
    num_views = len(rgb)

    # Order cameras into cockpit 2x3 layout when matching the standard 6 surround cameras.
    name_to_idx = {name: i for i, name in enumerate(cam_names)}
    if num_views == 6 and all(name in name_to_idx for name in SURROUND_LAYOUT_ORDER):
        ordered_indices = [name_to_idx[name] for name in SURROUND_LAYOUT_ORDER]
    else:
        ordered_indices = list(range(min(num_views, 6)))
    ncols = 3 if len(ordered_indices) >= 3 else max(1, len(ordered_indices))
    nrows_per_group = int(np.ceil(len(ordered_indices) / ncols))

    layers = comparison_layers(detection, vector_map, score_thr)
    view_h, view_w = map(int, view_shapes[0, :2])
    aspect = max(1.3, min(3.0, view_w / max(view_h, 1)))
    nrows = 2 * nrows_per_group
    fig_w = 15.6
    row_h = (fig_w * 0.93 / ncols) / aspect
    fig_h = nrows * row_h + (nrows - 1) * 0.32 + 1.84
    figure = Figure(figsize=(fig_w, fig_h), dpi=140, facecolor=_BG_COLOR)
    grid = figure.add_gridspec(
        nrows,
        ncols,
        left=0.025,
        right=0.98,
        top=1 - 1.05 / fig_h,
        bottom=0.79 / fig_h,
        wspace=0.035,
        hspace=0.32 / row_h,
    )
    # Front and rear each get a pair of rows, with matching cameras in the same column.
    for slot, cam_idx in enumerate(ordered_indices):
        row, col = divmod(slot, ncols)
        camera = cam_names[cam_idx].removeprefix("CAM_").replace("_", " ")
        for idx, (boxes, labels, _, vectors) in enumerate(layers):
            axis = figure.add_subplot(grid[2 * row + idx, col])
            _draw_camera_overlay(
                axis,
                rgb[cam_idx],
                projections[cam_idx],
                view_shapes[cam_idx],
                boxes=boxes,
                box_labels=labels,
                vectors=vectors,
            )
            axis.set_title(camera, loc="left", fontsize=9, weight="bold", color=_TITLE_COLOR, pad=4)
            axis.set_title(
                "Ground truth" if idx == 0 else "Prediction",
                loc="right",
                fontsize=9,
                weight="bold",
                color=_SUBTITLE_COLOR if idx == 0 else "#0D7779",
                pad=4,
            )

    tasks = []
    if detection is not None:
        tasks.append("3D detection")
    if vector_map is not None:
        tasks.append("vector map")
    figure.text(
        0.025,
        1 - 0.36 / fig_h,
        f"Surround cameras · {' + '.join(tasks)}",
        fontsize=17,
        weight="bold",
        color=_TITLE_COLOR,
    )
    subtitle = f"Prediction score ≥ {score_thr:g}"
    if header_meta:
        subtitle = f"{header_meta} · {subtitle}"
    figure.text(0.025, 1 - 0.62 / fig_h, subtitle, fontsize=9.5, color=_SUBTITLE_COLOR)
    handles = _scene_legend(detection, vector_map, layers)
    if handles:
        figure.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.13 / fig_h),
            ncol=min(7, len(handles)),
            frameon=False,
            fontsize=8.7,
        )
    return _save_or_encode(figure, output_path)


def _gltf_xyz(xyz):
    """Convert ego Z-up ``(x, y, z)`` into glTF Y-up ``(x, z, -y)``."""
    arr = np.asarray(xyz, dtype=np.float32)
    return arr[..., [0, 2, 1]] * np.array([1.0, 1.0, -1.0], dtype=np.float32)


def _rgba_linear(color_hex: str, alpha: int = 255):
    srgb = np.array([int(color_hex[s : s + 2], 16) for s in (1, 3, 5)], dtype=np.float64) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return np.r_[np.rint(linear * 255), alpha].astype(np.uint8)


def _unlit(tree):
    used = tree.setdefault("extensionsUsed", [])
    if "KHR_materials_unlit" not in used:
        used.append("KHR_materials_unlit")
    for material in tree.get("materials", []):
        material.setdefault("extensions", {})["KHR_materials_unlit"] = {}


def _add_lines_3d(scene, name: str, segments_or_polylines, color_hex: str, alpha: int = 255):
    lines = [np.asarray(line, dtype=np.float32) for line in segments_or_polylines if len(line) >= 2]
    if not lines:
        return
    lengths = [len(line) for line in lines]
    ends = np.cumsum([0, *lengths])
    entities = [trimesh.path.entities.Line(np.arange(s, e)) for s, e in zip(ends, ends[1:])]
    path = trimesh.path.Path3D(
        entities=entities,
        vertices=_gltf_xyz(np.concatenate(lines, axis=0)),
        process=False,
        colors=np.tile(_rgba_linear(color_hex, alpha), (len(entities), 1)),
    )
    scene.add_geometry(path, geom_name=name)


def _add_strokes_3d(scene, name, polylines, color, width):
    """Give annotations a metric width in GLB viewers that draw lines one pixel wide."""
    parts = [np.stack((line[:-1], line[1:]), axis=1) for line in polylines if len(line) > 1]
    if not parts:
        return
    segments = np.concatenate(parts)
    delta = segments[:, 1] - segments[:, 0]
    length = np.linalg.norm(delta, axis=1)
    keep = length > 1e-5
    if not keep.any():
        return
    forward = delta[keep] / length[keep, None]
    # Pick a stable perpendicular even for vertical box edges.
    reference = np.eye(3)[np.abs(forward).argmin(axis=1)]
    side = np.cross(forward, reference)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(forward, side)
    ring = np.stack((-side - up, -side + up, side + up, side - up), axis=1) * (width / 2)
    corners = segments[keep, :, None, :] + ring[:, None, :, :]
    offsets = 8 * np.arange(len(corners))[:, None, None]
    material = trimesh.visual.material.PBRMaterial(baseColorFactor=_rgba_linear(color), doubleSided=True)
    mesh = trimesh.Trimesh(
        vertices=_gltf_xyz(corners.reshape(-1, 3)),
        faces=(offsets + BOX_TRIANGLES).reshape(-1, 3),
        process=False,
        visual=trimesh.visual.TextureVisuals(material=material),
    )
    scene.add_geometry(mesh, geom_name=name)


def _height_colors(xyz):
    """Stable elevation scale in ego metres across GT, prediction and validation frames."""
    heights = (-1.0, 0.0, 0.6, 1.8, 3.5, 7.0)
    colors = np.array([_rgba_linear(c) for c in ("#526578", "#8297B0", "#68BEDE", "#9BD8DD", "#E0EACF", "#FFE4B9")])
    return np.column_stack([np.interp(xyz[:, 2], heights, channel) for channel in colors.T]).astype(np.uint8)


def _add_reference_plane(scene, bounds_xy):
    """Keep point/box contrast in light viewers. Back-face culling exposes the underside."""
    x0, y0, x1, y1 = bounds_xy
    z = min(-0.5, scene.bounds[0, 1] - 0.10)  # glTF Y is ego height
    vertices = _gltf_xyz([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
    mat = trimesh.visual.material.PBRMaterial(baseColorFactor=_rgba_linear("#132436"), doubleSided=False)
    plane = trimesh.Trimesh(
        vertices=vertices,
        faces=[[0, 1, 2], [0, 2, 3]],
        process=False,
        visual=trimesh.visual.TextureVisuals(material=mat),
    )
    scene.add_geometry(plane, geom_name="Reference plane")


def _add_ego_vehicle_and_grid_3d(scene, bounds_xy, *, dark=False):
    _add_lines_3d(scene, "Metric grid (10m)", metric_grid(bounds_xy), "#344D65" if dark else "#CBD5E1", alpha=110)

    # 3D Ego vehicle chassis box [-1.4, 2.8] x [-0.95, 0.95] x [0.0, 1.48]
    x0, x1, y0, y1, z0, z1 = -1.4, 2.8, -0.95, 0.95, 0.0, 1.48
    ego_corners = np.array(
        [
            [x0, y0, z0],
            [x0, y0, z1],
            [x0, y1, z1],
            [x0, y1, z0],
            [x1, y0, z0],
            [x1, y0, z1],
            [x1, y1, z1],
            [x1, y1, z0],
        ],
        dtype=np.float32,
    )
    mat = trimesh.visual.material.PBRMaterial(
        baseColorFactor=_rgba_linear("#386585" if dark else "#1E293B"),
        doubleSided=True,
    )
    ego_mesh = trimesh.Trimesh(
        vertices=_gltf_xyz(ego_corners),
        faces=BOX_TRIANGLES,
        process=False,
        visual=trimesh.visual.TextureVisuals(material=mat),
    )
    scene.add_geometry(ego_mesh, geom_name="Ego vehicle")
    _add_strokes_3d(
        scene,
        "Ego heading",
        [
            np.array([[0.0, 0.0, 1.6], [2.6, 0.0, 1.6]]),
            np.array([[1.65, 0.6, 1.6], [2.6, 0.0, 1.6], [1.65, -0.6, 1.6]]),
        ],
        "#71E4FF",
        0.15,
    )


def _add_camera_frustums_3d(scene, images_rgb, metainfo, *, frustum_depth: float = 2.6, max_tex_width: int = 352):
    """Embed 6 textured 3D camera frustum screens around the ego vehicle using exact pinhole calibration."""
    rgb = _tensor_views_to_uint8_rgb(images_rgb)
    if rgb is None or len(rgb) == 0:
        return
    calib = camera_pixel_projections(metainfo, image_hw=rgb.shape[1:3])
    if calib is None:
        return
    projections, view_shapes, cam_names = calib

    uv = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)

    for idx in range(min(len(rgb), len(projections))):
        P = projections[idx]
        M = P[:, :3]
        if abs(np.linalg.det(M)) < 1e-8:
            continue
        M_inv = np.linalg.inv(M)
        cam_center = -M_inv @ P[:, 3]  # Exact 3D camera optical center in ego coordinates
        h, w = int(view_shapes[idx, 0]), int(view_shapes[idx, 1])
        pixel_corners = np.array(
            [[0.0, 0.0, 1.0], [w - 1.0, 0.0, 1.0], [w - 1.0, h - 1.0, 1.0], [0.0, h - 1.0, 1.0]],
            dtype=np.float64,
        )
        # X(u, v, d) = C + d * M^-1 @ [u, v, 1]^T
        quad_ego = cam_center[None, :] + frustum_depth * (pixel_corners @ M_inv.T)

        cropped = rgb[idx, :h, :w]
        pil_img = Image.fromarray(cropped)
        if pil_img.width > max_tex_width:
            new_h = max(16, round(pil_img.height * max_tex_width / pil_img.width))
            pil_img = pil_img.resize((max_tex_width, new_h), Image.Resampling.BILINEAR)

        mat = trimesh.visual.material.PBRMaterial(baseColorTexture=pil_img, doubleSided=True)
        mesh = trimesh.Trimesh(
            vertices=_gltf_xyz(quad_ego),
            faces=faces,
            visual=trimesh.visual.TextureVisuals(uv=uv, material=mat),
            process=False,
        )
        cam_label = cam_names[idx]
        scene.add_geometry(mesh, geom_name=f"Camera · {cam_label}")

        frustum_rays = [np.stack((cam_center, quad_ego[c]), axis=0) for c in range(4)]
        frustum_border = [np.stack((quad_ego[c], quad_ego[(c + 1) % 4]), axis=0) for c in range(4)]
        _add_lines_3d(scene, f"Frustum · {cam_label}", [*frustum_rays, *frustum_border], "#38BDF8", alpha=170)


def _colorize_lidar_from_cameras(xyz, images_rgb, metainfo, default_hex=POINT_COLOR):
    base_rgba = np.tile(_rgba_linear(default_hex, alpha=215), (len(xyz), 1))
    rgb = _tensor_views_to_uint8_rgb(images_rgb)
    if rgb is None or len(rgb) == 0:
        return base_rgba
    calib = camera_pixel_projections(metainfo, image_hw=rgb.shape[1:3])
    if calib is None:
        return base_rgba
    projections, view_shapes, _ = calib
    hom = np.concatenate((xyz, np.ones((len(xyz), 1), dtype=np.float64)), axis=-1)
    colored = np.zeros(len(xyz), dtype=bool)
    for idx in range(min(len(rgb), len(projections))):
        remaining = np.flatnonzero(~colored)
        if not len(remaining):
            break
        cam = hom[remaining] @ projections[idx].T
        z = cam[:, 2]
        front = z > 0.35
        if not front.any():
            continue
        sub_ids = remaining[front]
        uv = np.rint(cam[front, :2] / z[front, None]).astype(np.int64)
        h, w = int(view_shapes[idx, 0]), int(view_shapes[idx, 1])
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        if not inside.any():
            continue
        hit_ids = sub_ids[inside]
        hit_uv = uv[inside]
        srgb = rgb[idx, hit_uv[:, 1], hit_uv[:, 0]].astype(np.float64) / 255.0
        linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
        base_rgba[hit_ids, :3] = np.rint(linear * 255).astype(np.uint8)
        base_rgba[hit_ids, 3] = 240
        colored[hit_ids] = True
    return base_rgba


def _clip_polyline_xy(points_xy, roi_box):
    geom = LineString(points_xy).intersection(roi_box)
    if geom.is_empty:
        return
    if geom.geom_type in ("LineString", "LinearRing"):
        if geom.length > 1e-5:
            yield np.asarray(geom.coords, dtype=np.float32)[:, :2]
    elif hasattr(geom, "geoms"):
        for part in geom.geoms:
            if part.geom_type in ("LineString", "LinearRing") and part.length > 1e-5:
                yield np.asarray(part.coords, dtype=np.float32)[:, :2]


def write_multitask_glb(
    output: Path,
    *,
    points=None,
    boxes=None,
    box_labels=None,
    class_names=DETECTION_CLASSES,
    det_bounds_xy=None,
    vectors=None,
    map_bounds_xy=None,
    occ_labels=None,
    occ_surface=None,
    occ_valid=None,
    occ_bounds=None,
    occ_colors=None,
    occ_names=None,
    free_class: int = 0,
    images_rgb=None,
    metainfo=None,
    sample_token: str = "",
    max_points: int = 30000,
    lidar_view: bool = False,
):
    """Export a self-contained metric 3D glTF binary (.glb) combining camera frustums, boxes, vector map, OCC, and LiDAR."""
    scene = trimesh.Scene(metadata=dict(frame=str(sample_token), ego_to_gltf="(x,y,z) -> (x,z,-y)", unit="m"))

    full_xy = det_bounds_xy or map_bounds_xy
    if det_bounds_xy is not None and map_bounds_xy is not None:
        full_xy = tuple(fn(x, y) for fn, x, y in zip((min, min, max, max), det_bounds_xy, map_bounds_xy))
    if full_xy is None and occ_bounds is not None:
        full_xy = (occ_bounds[0], occ_bounds[1], occ_bounds[3], occ_bounds[4])
    if full_xy is None:
        full_xy = (-30.0, -30.0, 80.0, 30.0)

    voxel_view = occ_surface is not None or occ_labels is not None
    _add_ego_vehicle_and_grid_3d(scene, bounds_xy=full_xy, dark=lidar_view or voxel_view)
    if images_rgb is not None and metainfo is not None:
        _add_camera_frustums_3d(scene, images_rgb, metainfo)

    # Keep exactly the same finite points and colours for GT and prediction.
    pts = _to_numpy(points)
    if pts is not None and len(pts):
        xyz = pts[:, :3]
        keep = (
            np.isfinite(xyz).all(axis=1)
            & (xyz[:, 0] >= full_xy[0])
            & (xyz[:, 0] < full_xy[2])
            & (xyz[:, 1] >= full_xy[1])
            & (xyz[:, 1] < full_xy[3])
        )
        xyz = xyz[keep]
        if len(xyz) > max_points:
            xyz = xyz[np.linspace(0, len(xyz) - 1, max_points, dtype=int)]
        if len(xyz):
            rgba = _height_colors(xyz) if lidar_view else _colorize_lidar_from_cameras(xyz, images_rgb, metainfo)
            scene.add_geometry(trimesh.points.PointCloud(_gltf_xyz(xyz), colors=rgba), geom_name="LiDAR")

    # Match the box centres selected for the corresponding BEV or voxel preview.
    boxes, labels_np, _ = _filter_boxes_in_roi(boxes, box_labels, bounds_xy=det_bounds_xy or full_xy)
    if boxes is not None and len(boxes):
        corners = _to_numpy(boxes.corners)
        labels_np = labels_np.astype(int) if labels_np is not None else np.full(len(corners), -1)
        unique_cls = np.unique(labels_np)
        for cls_id in unique_cls:
            mask = labels_np == cls_id
            cls_corners = corners[mask]
            color_hex = DETECTION_COLORS[cls_id % len(DETECTION_COLORS)] if cls_id >= 0 else DEFAULT_BOX_COLOR
            cls_label = class_names[cls_id] if 0 <= cls_id < len(class_names) else "box"

            if voxel_view:
                color_hex = VOXEL_BOX_COLOR
            elif lidar_view:
                color_hex = {"car": "#2AE8AF", "truck": "#94ACFF", "pedestrian": "#FF709C"}.get(cls_label, color_hex)
            else:
                verts = _gltf_xyz(cls_corners.reshape(-1, 3))
                offsets = 8 * np.arange(len(cls_corners), dtype=np.int64)[:, None, None]
                faces = (offsets + BOX_TRIANGLES[None, :, :]).reshape(-1, 3)
                mat = trimesh.visual.material.PBRMaterial(
                    baseColorFactor=_rgba_linear(color_hex, alpha=72),
                    alphaMode="BLEND",
                    doubleSided=True,
                )
                box_mesh = trimesh.Trimesh(
                    vertices=verts,
                    faces=faces,
                    process=False,
                    visual=trimesh.visual.TextureVisuals(material=mat),
                )
                scene.add_geometry(box_mesh, geom_name=f"Boxes · {cls_label}")

            edges = list(cls_corners[:, BOX_EDGES].reshape(-1, 2, 3))
            box_mid = 0.5 * (cls_corners[:, 0] + cls_corners[:, 6])
            front_mid = 0.5 * (cls_corners[:, 4] + cls_corners[:, 6])
            stems = list(np.stack((box_mid, front_mid), axis=1))
            if lidar_view or voxel_view:
                _add_strokes_3d(
                    scene, f"Box outlines · {cls_label}", [*edges, *stems], color_hex, 0.13 if lidar_view else 0.065
                )
            else:
                _add_lines_3d(scene, f"Box outlines · {cls_label}", [*edges, *stems], color_hex)

    # 3. Full-range 3D Vector Map Polylines on z = 0.03 m.
    if vectors is not None and len(vectors) > 0:
        m_xy = map_bounds_xy or full_xy
        roi = box(float(m_xy[0]), float(m_xy[1]), float(m_xy[2]), float(m_xy[3]))
        v_pts = _to_numpy(vectors.points)
        v_cls = _to_numpy(vectors.labels).astype(int)
        for index, name in enumerate(MAP_CLASSES):
            lines_3d = []
            for xy in v_pts[v_cls == index]:
                for clipped in _clip_polyline_xy(xy, roi):
                    z_col = np.full((len(clipped), 1), 0.03, dtype=np.float32)
                    lines_3d.append(np.concatenate((clipped, z_col), axis=1))
            if lidar_view:
                _add_strokes_3d(scene, f"Map · {name}", lines_3d, ("#5E96FF", "#F27DD6", "#FF9448")[index], 0.20)
            else:
                _add_lines_3d(scene, f"Map · {name}", lines_3d, MAP_COLORS[index])

    # 4. Native-height 3D Semantic Occupancy exterior voxel surface meshes.
    if occ_surface is None and occ_labels is not None and occ_valid is not None and occ_bounds is not None:
        occ_surface = voxel_surface(occ_labels, occ_valid, occ_bounds, free_class=free_class)
    if occ_surface and occ_colors is not None and occ_names is not None:
        quads = np.concatenate([batch.quads for batch in occ_surface])
        classes = np.concatenate([batch.classes for batch in occ_surface])
        light = np.concatenate([batch.light for batch in occ_surface])
        for category in np.unique(classes):
            cells = quads[classes == category]
            vertices = _gltf_xyz(cells.reshape(-1, 3))
            offsets = 4 * np.arange(len(cells), dtype=np.int64)[:, None, None]
            faces = (offsets + np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)).reshape(-1, 3)
            material = trimesh.visual.material.PBRMaterial(
                baseColorFactor=_rgba_linear(occ_colors[int(category)]), doubleSided=True
            )
            rgba = np.full((len(vertices), 4), 255, dtype=np.uint8)
            rgba[:, :3] = light[classes == category].reshape(-1, 1)
            visual = trimesh.visual.TextureVisuals(material=material)
            visual.vertex_attributes["color"] = rgba
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False, visual=visual)
            scene.add_geometry(mesh, geom_name=f"Occupancy · {occ_names[int(category)]}")

    if lidar_view or voxel_view:
        _add_reference_plane(scene, full_xy)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.glb")
    temporary.write_bytes(trimesh.exchange.gltf.export_glb(scene, include_normals=False, tree_postprocessor=_unlit))
    temporary.replace(output)
    return output


def write_preview_scenes(
    directory,
    *,
    detection=None,
    vector_map=None,
    occupancy=None,
    points=None,
    det_map_points=None,
    vis_det_map_3d=True,
    images_rgb=None,
    metainfo=None,
    sample_token="",
    score_thr=0.25,
    suffix="",
    header_meta="",
):
    """Export matched pairs for the sensor overview, detection/map cloud and occupancy."""
    directory = Path(directory)
    layers = comparison_layers(detection, vector_map, score_thr)
    paths = {}
    if occupancy is not None:
        gt = _to_numpy(occupancy["occ_gt"])
        pred = _to_numpy(occupancy["occ_pred"])
        if gt.shape != pred.shape:
            raise ValueError(f"Mismatched occupancy shapes: GT {gt.shape} vs Pred {pred.shape}.")
        names, colors, free_class = resolve_occ_palette(
            occupancy.get("class_groups"),
            num_classes=occupancy.get("num_classes", 18),
            free_class=occupancy.get("free_class", 0),
        )
        # Ground truth defines visibility for both scenes, including predictions in unknown space.
        valid = gt != 255
        surfaces = [voxel_surface(grid, valid, occupancy["grid_range"], free_class=free_class) for grid in (gt, pred)]
        paths["occupancy_voxels"] = render_voxel_pair(
            directory / f"occupancy_voxels{suffix}.png",
            gt,
            pred,
            occupancy["grid_range"],
            names,
            colors,
            free_class,
            layers,
            header_meta,
            surfaces,
        )

    for idx, (name, (boxes, labels, _, vectors)) in enumerate(zip(("ground_truth", "prediction"), layers)):
        common = dict(
            boxes=boxes,
            box_labels=labels,
            class_names=detection.get("class_names", DETECTION_CLASSES) if detection else DETECTION_CLASSES,
            sample_token=sample_token,
        )
        if detection is not None or vector_map is not None:
            scene = dict(
                det_bounds_xy=detection["bounds_xy"] if detection else None,
                map_bounds_xy=vector_map["bounds_xy"] if vector_map else None,
                vectors=vectors,
                **common,
            )
            if vis_det_map_3d:
                paths[f"det_map_{name}"] = write_multitask_glb(
                    directory / f"det_map_{name}{suffix}.glb",
                    points=det_map_points if det_map_points is not None else points,
                    lidar_view=True,
                    max_points=120000,
                    **scene,
                )
            paths[name] = write_multitask_glb(
                directory / f"{name}{suffix}.glb",
                points=points,
                images_rgb=images_rgb,
                metainfo=metainfo,
                **scene,
            )
        if occupancy is not None:
            # Use only the grid's bounds to frame the scene and select near-field boxes.
            paths[f"occupancy_{name}"] = write_multitask_glb(
                directory / f"occupancy_{name}{suffix}.glb",
                occ_surface=surfaces[idx],
                occ_bounds=occupancy["grid_range"],
                occ_colors=colors,
                occ_names=names,
                free_class=free_class,
                **common,
            )
    return paths
