"""Per-task and multi-task 2D BEV visualizations for Trackio and offline review."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import torch

if "MPLCONFIGDIR" not in os.environ:
    _default_mpl = Path.home() / ".config" / "matplotlib"
    if not os.access(_default_mpl, os.W_OK):
        _fallback_mpl = Path(tempfile.gettempdir()) / f"drivetasklab-mpl-{os.getuid()}"
        _fallback_mpl.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(_fallback_mpl)

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch, Polygon, Rectangle

DETECTION_CLASSES = (
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
)
DETECTION_COLORS = (
    "#0D8A8F",  # car - teal
    "#3B62A6",  # truck - royal blue
    "#D47E2A",  # construction_vehicle - amber
    "#C85347",  # bus - vermilion
    "#6852A3",  # trailer - indigo
    "#8D6748",  # barrier - earth brown
    "#8E52B8",  # motorcycle - violet
    "#C79A1B",  # bicycle - gold
    "#C23B78",  # pedestrian - magenta
    "#E06D1F",  # traffic_cone - safety orange
)
DEFAULT_BOX_COLOR = "#007E8A"
POINT_COLOR = "#7A899E"
MAP_CLASSES = ("divider", "ped_crossing", "boundary")
MAP_COLORS = ("#2F5FD0", "#C23B85", "#C86419")

# PanoBench raw 17-class palette (index 0 = Free, plus trailing Unobserved).
PANOBENCH_OCC_NAMES = (
    "Free",
    "Barrier",
    "Bicycle",
    "Bus",
    "Car",
    "Construction vehicle",
    "Motorcycle",
    "Pedestrian",
    "Traffic cone",
    "Trailer",
    "Truck",
    "Drivable surface",
    "Other flat",
    "Sidewalk",
    "Terrain",
    "Manmade",
    "Vegetation",
    "Unobserved",
)
PANOBENCH_OCC_COLORS = (
    "#EEF2F6",
    "#AD775D",
    "#F7D05D",
    "#CA6154",
    "#118387",
    "#D78638",
    "#C39BDE",
    "#AF4980",
    "#EFAC59",
    "#624F9D",
    "#4F65A0",
    "#9CB5D1",
    "#A9B2BB",
    "#D7C2A1",
    "#BA9878",
    "#637284",
    "#4E8F58",
    "#26364A",
)

# Occ3D-nuScenes 18-class palette (index 0 = Others, 1..16 = foreground, 17 = Free, plus trailing Unobserved).
OCC3D_NAMES = (
    "Others",
    *PANOBENCH_OCC_NAMES[1:17],
    "Free",
    "Unobserved",
)
OCC3D_COLORS = (
    "#7D8A99",
    *PANOBENCH_OCC_COLORS[1:17],
    "#EEF2F6",
    "#26364A",
)

ERROR_NAMES = (
    "True free",
    "Ground match",
    "Object match",
    "Class mismatch",
    "False positive",
    "Missed object (FN)",
    "Unobserved",
)
ERROR_COLORS = (
    "#EEF2F6",
    "#DDF0E7",
    "#139A6F",
    "#E5A000",
    "#E04F3E",
    "#2B6CB0",
    "#26364A",
)
_GROUND_KEYWORDS = ("drivable", "sidewalk", "ground", "terrain", "flat")

_BG_COLOR = "#F4F7FB"
_TITLE_COLOR = "#16263B"
_SUBTITLE_COLOR = "#4A5B73"
_SPINE_COLOR = "#C5D1E0"
_GRID_COLOR = "#DCE5F0"


def resolve_occ_palette(class_groups=None, *, num_classes=18, free_class=0):
    """Return ``(class_names_with_unobserved, hex_colors_with_unobserved, free_class)``."""
    if class_groups is not None:
        names = tuple(name.replace("_", " ").capitalize() for name, _ in class_groups)
        colors = tuple(PANOBENCH_OCC_COLORS[labels[0]] for _, labels in class_groups)
        return (*names, PANOBENCH_OCC_NAMES[-1]), (*colors, PANOBENCH_OCC_COLORS[-1]), 0
    if num_classes == 18 and free_class == 17:
        return OCC3D_NAMES, OCC3D_COLORS, 17
    if num_classes == 17 and free_class == 0:
        return PANOBENCH_OCC_NAMES, PANOBENCH_OCC_COLORS, 0
    # Generic fallback for custom class counts.
    base_names = []
    base_colors = []
    palette_cycle = PANOBENCH_OCC_COLORS[1:-1]
    for idx in range(num_classes):
        if idx == free_class:
            base_names.append("Free")
            base_colors.append("#EEF2F6")
        else:
            base_names.append(f"Class {idx}")
            base_colors.append(palette_cycle[idx % len(palette_cycle)])
    return (*base_names, "Unobserved"), (*base_colors, "#26364A"), free_class


def top_occupancy(labels, valid, num_classes=len(PANOBENCH_OCC_NAMES) - 1, *, free_class=0):
    """Select the highest visible occupied voxel in each XY column."""
    labels = np.asarray(labels)
    valid = np.asarray(valid, dtype=bool)
    surface = np.where(valid.any(axis=-1), free_class, num_classes)
    for z in range(labels.shape[-1]):
        slab = labels[..., z]
        occupied = valid[..., z] & (slab >= 0) & (slab < num_classes) & (slab != free_class)
        np.copyto(surface, slab, where=occupied)
    return surface


def corridor_profile_xz(labels, valid, y_edges_or_bounds, *, corridor_half_width=2.4, num_classes=17, free_class=0):
    """Project occupied foreground voxels within ``|y| <= corridor_half_width`` onto the X-Z plane.

    Picks the occupied voxel closest to ``y = 0`` at each ``(x, z)`` cell, falling back to
    ``free_class`` if any corridor voxel at ``(x, z)`` is observed, else ``num_classes`` (Unobserved).
    Returns array with shape ``(nx, nz)``.
    """
    labels = np.asarray(labels)
    valid = np.asarray(valid, dtype=bool)
    nx, ny, nz = labels.shape
    ymin, ymax = y_edges_or_bounds
    y_centres = ymin + (np.arange(ny) + 0.5) * ((ymax - ymin) / max(ny, 1))
    mask_y = np.abs(y_centres) <= corridor_half_width
    if not mask_y.any():
        mask_y[np.argmin(np.abs(y_centres))] = True
    indices = np.flatnonzero(mask_y)
    # Sort from outer corridor edges inward so closer-to-center overwrites farther cells.
    order = indices[np.argsort(-np.abs(y_centres[indices]))]
    sub_valid = valid[:, order, :]
    profile = np.where(sub_valid.any(axis=1), free_class, num_classes)
    for y_idx in order:
        slab = labels[:, y_idx, :]
        v = valid[:, y_idx, :]
        occupied = v & (slab >= 0) & (slab < num_classes) & (slab != free_class)
        np.copyto(profile, slab, where=occupied)
    return profile


def occupancy_error_surface(gt_surface, pred_surface, *, unobserved_id, free_class=0, class_names=None):
    """Classify each XY top-surface cell into ground/object agreement and FP/FN buckets (0..6)."""
    err = np.full(gt_surface.shape, 6, dtype=np.uint8)
    obs = gt_surface != unobserved_id
    ground_ids = set()
    if class_names:
        for idx, name in enumerate(class_names):
            low = name.lower()
            if idx != free_class and idx != unobserved_id and any(k in low for k in _GROUND_KEYWORDS):
                ground_ids.add(idx)
    gt_free = obs & (gt_surface == free_class)
    pr_free = obs & (pred_surface == free_class)
    gt_ground = obs & np.isin(gt_surface, list(ground_ids)) if ground_ids else np.zeros_like(obs)
    pr_ground = obs & np.isin(pred_surface, list(ground_ids)) if ground_ids else np.zeros_like(obs)
    gt_obj = obs & ~gt_free & ~gt_ground
    pr_obj = obs & (pred_surface != unobserved_id) & ~pr_free & ~pr_ground

    err[gt_free & pr_free] = 0  # True free
    # Ground vs ground
    err[gt_ground & pr_ground & (gt_surface == pred_surface)] = 1  # Ground match
    err[gt_ground & pr_ground & (gt_surface != pred_surface)] = 3  # Ground class mismatch
    # Object vs object
    err[gt_obj & pr_obj & (gt_surface == pred_surface)] = 2  # Object match
    err[gt_obj & pr_obj & (gt_surface != pred_surface)] = 3  # Object class mismatch
    # False positive: pred object over GT free/ground, or pred ground over GT free
    err[((gt_free | gt_ground) & pr_obj) | (gt_free & pr_ground)] = 4
    # False negative: GT object predicted as free/ground, or GT ground predicted as free
    err[(gt_obj & (pr_free | pr_ground)) | (gt_ground & pr_free)] = 5
    return err


def occupancy_frame_stats(gt, pred, *, num_classes, free_class=0):
    """Compute per-frame 3D foreground IoU, foreground recall, and semantic accuracy on valid voxels."""
    gt = np.asarray(gt)
    pred = np.asarray(pred)
    valid = (gt != 255) & (gt >= 0) & (gt < num_classes)
    if not valid.any():
        return dict(fg_iou=float("nan"), fg_recall=float("nan"), sem_acc=float("nan"))
    g = gt[valid]
    p = pred[valid]
    g_fg = g != free_class
    p_fg = (p != free_class) & (p < num_classes)
    inter = int(np.count_nonzero(g_fg & p_fg))
    union = int(np.count_nonzero(g_fg | p_fg))
    gt_fg_count = int(np.count_nonzero(g_fg))
    fg_iou = inter / union if union else float("nan")
    fg_recall = inter / gt_fg_count if gt_fg_count else float("nan")
    fg_exact = int(np.count_nonzero(g_fg & (g == p)))
    sem_acc = fg_exact / gt_fg_count if gt_fg_count else float(np.mean(g == p))
    return dict(fg_iou=fg_iou, fg_recall=fg_recall, sem_acc=sem_acc)


def _to_numpy(array):
    if array is None:
        return None
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def _hex_to_rgba(color, alpha=1.0):
    rgb = tuple(int(color[i : i + 2], 16) / 255.0 for i in (1, 3, 5))
    return (*rgb, float(alpha))


def _draw_ego_and_guides(axis, bounds_xy, *, occ_roi_xy=None, show_rings=True):
    xmin, ymin, xmax, ymax = bounds_xy
    span = max(xmax - xmin, ymax - ymin)
    if show_rings and span >= 50.0:
        for radius in (20.0, 40.0, 60.0):
            if xmin < radius <= xmax or ymin < radius <= ymax:
                circle = Circle(
                    (0.0, 0.0),
                    radius,
                    fill=False,
                    edgecolor="#CBD6E4",
                    linewidth=0.65,
                    linestyle=(0, (4, 4)),
                    zorder=1,
                )
                axis.add_patch(circle)
                if radius + 1.0 < xmax and ymin + 2.5 < 0 < ymax:
                    axis.text(
                        radius + 0.6,
                        -1.2,
                        f"{int(radius)}m",
                        fontsize=6.5,
                        color="#8898AD",
                        va="top",
                        zorder=2,
                    )
    if occ_roi_xy is not None:
        ox0, oy0, ox1, oy1 = occ_roi_xy
        if (ox0, oy0, ox1, oy1) != (xmin, ymin, xmax, ymax):
            rect = Rectangle(
                (ox0, oy0),
                ox1 - ox0,
                oy1 - oy0,
                fill=False,
                edgecolor="#7F92AA",
                linewidth=0.85,
                linestyle="--",
                alpha=0.75,
                zorder=2,
            )
            axis.add_patch(rect)
    # Ego vehicle footprint (~4.5m x 1.9m) centered around rear/reference origin with +X nose.
    if xmin <= 0 <= xmax and ymin <= 0 <= ymax:
        body = Rectangle((-1.4, -0.95), 4.2, 1.9, facecolor="#16263B", edgecolor="white", linewidth=0.7, zorder=6)
        nose = Polygon(
            [[1.4, -0.82], [2.75, 0.0], [1.4, 0.82]],
            closed=True,
            facecolor="#38BDF8",
            edgecolor="none",
            zorder=7,
        )
        axis.add_patch(body)
        axis.add_patch(nose)


def _style_bev_axis(axis, bounds_xy, *, grid=True):
    xmin, ymin, xmax, ymax = bounds_xy
    axis.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal", facecolor="white")
    x_step = 20.0 if (xmax - xmin) >= 70.0 else 10.0
    y_step = 15.0 if (ymax - ymin) >= 45.0 else 5.0
    x_start = np.ceil(xmin / x_step) * x_step
    y_start = np.ceil(ymin / y_step) * y_step
    xticks = np.arange(x_start, xmax + 1e-6, x_step)
    yticks = np.arange(y_start, ymax + 1e-6, y_step)
    if len(xticks) >= 2:
        axis.set_xticks(xticks)
    if len(yticks) >= 2:
        axis.set_yticks(yticks)
    axis.tick_params(labelsize=8, colors="#4F6078", length=2, color=_SPINE_COLOR, pad=3)
    if grid:
        axis.grid(color=_GRID_COLOR, linewidth=0.6, alpha=0.8, zorder=0)
    for spine in axis.spines.values():
        spine.set_color(_SPINE_COLOR)
        spine.set_linewidth(0.85)


def _filter_boxes_in_roi(boxes, labels=None, scores=None, bounds_xy=None):
    if boxes is None or len(boxes) == 0:
        return boxes, _to_numpy(labels), _to_numpy(scores)
    labels_np = _to_numpy(labels)
    scores_np = _to_numpy(scores)
    if bounds_xy is not None:
        xmin, ymin, xmax, ymax = bounds_xy
        centres = _to_numpy(boxes.gravity_center)[:, :2]
        keep = (centres[:, 0] >= xmin) & (centres[:, 0] < xmax) & (centres[:, 1] >= ymin) & (centres[:, 1] < ymax)
        keep_t = torch.from_numpy(keep).to(boxes.tensor.device)
        boxes = boxes[keep_t]
        if labels_np is not None:
            labels_np = labels_np[keep]
        if scores_np is not None:
            scores_np = scores_np[keep]
    return boxes, labels_np, scores_np


def draw_detection_panel(
    axis,
    boxes,
    *,
    labels=None,
    scores=None,
    points=None,
    bounds_xy=(-30.0, -30.0, 80.0, 30.0),
    class_names=DETECTION_CLASSES,
    occ_roi_xy=None,
    annotate_scores=False,
):
    """Draw 3D detection boxes in BEV with semantic colors, heading stems, and optional LiDAR/velocities."""
    xmin, ymin, xmax, ymax = bounds_xy
    _style_bev_axis(axis, bounds_xy, grid=True)
    _draw_ego_and_guides(axis, bounds_xy, occ_roi_xy=occ_roi_xy, show_rings=True)

    pts = _to_numpy(points)
    if pts is not None and len(pts):
        near = (pts[:, 0] >= xmin) & (pts[:, 0] < xmax) & (pts[:, 1] >= ymin) & (pts[:, 1] < ymax)
        sub = pts[near]
        if len(sub) > 35000:
            step = max(1, len(sub) // 35000)
            sub = sub[::step]
        if len(sub):
            axis.scatter(sub[:, 0], sub[:, 1], s=0.35, c=POINT_COLOR, alpha=0.32, linewidths=0, zorder=2, rasterized=True)

    boxes, labels_np, scores_np = _filter_boxes_in_roi(boxes, labels, scores, bounds_xy)
    if boxes is None or len(boxes) == 0:
        return 0, {}

    corners = _to_numpy(boxes.corners)  # (N, 8, 3); bottom corners: 0(RR), 3(RL), 7(FL), 4(FR)
    footprints = corners[:, [0, 3, 7, 4], :2]
    centres = 0.5 * (corners[:, 0, :2] + corners[:, 7, :2])
    front_mid = 0.5 * (corners[:, 4, :2] + corners[:, 7, :2])
    front_edges = corners[:, [4, 7], :2]

    edge_colors = []
    fill_colors = []
    counts = {}
    for idx in range(len(boxes)):
        cls_id = int(labels_np[idx]) if labels_np is not None and idx < len(labels_np) else -1
        hex_color = DETECTION_COLORS[cls_id % len(DETECTION_COLORS)] if 0 <= cls_id else DEFAULT_BOX_COLOR
        conf = float(scores_np[idx]) if scores_np is not None and idx < len(scores_np) else 1.0
        alpha_edge = float(np.clip(0.55 + 0.45 * conf, 0.55, 0.98))
        alpha_fill = float(np.clip(0.10 + 0.16 * conf, 0.10, 0.26))
        edge_colors.append(_hex_to_rgba(hex_color, alpha_edge))
        fill_colors.append(_hex_to_rgba(hex_color, alpha_fill))
        if 0 <= cls_id < len(class_names):
            name = class_names[cls_id]
            counts[name] = counts.get(name, 0) + 1

    axis.add_collection(PolyCollection(footprints, facecolors=fill_colors, edgecolors="none", zorder=3))
    outlines = corners[:, [0, 3, 7, 4, 0], :2]
    axis.add_collection(LineCollection(outlines, colors=edge_colors, linewidths=1.25, zorder=4))
    axis.add_collection(LineCollection(front_edges, colors=edge_colors, linewidths=2.1, zorder=5))
    heading_stems = np.stack((centres, front_mid), axis=1)
    axis.add_collection(LineCollection(heading_stems, colors=edge_colors, linewidths=1.1, zorder=5))

    tensor = _to_numpy(boxes.tensor)
    if tensor.shape[1] >= 9:
        vel = np.nan_to_num(tensor[:, 7:9], nan=0.0, posinf=0.0, neginf=0.0)
        speed = np.linalg.norm(vel, axis=1)
        moving = np.flatnonzero(speed >= 0.6)
        for idx in moving[:40]:
            end = centres[idx] + np.clip(vel[idx] * 0.6, -8.0, 8.0)
            arrow = FancyArrowPatch(
                centres[idx],
                end,
                arrowstyle="-|>,head_length=2.8,head_width=1.8",
                linewidth=0.85,
                color=edge_colors[idx],
                zorder=5,
            )
            axis.add_patch(arrow)

    if annotate_scores and scores_np is not None and len(scores_np):
        order = np.argsort(-scores_np)
        placed = []
        for idx in order[:18]:
            pos = centres[idx]
            if any(np.hypot(pos[0] - px, pos[1] - py) < 4.0 for px, py in placed):
                continue
            placed.append(pos)
            axis.text(
                pos[0],
                pos[1] + 0.9,
                f"{scores_np[idx]:.2f}",
                fontsize=6.5,
                color="#16263B",
                ha="center",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.72),
                zorder=6,
            )

    return len(boxes), counts


def draw_map_panel(
    axis,
    vectors,
    *,
    bounds_xy=(-30.0, -30.0, 80.0, 30.0),
    map_classes=MAP_CLASSES,
    occ_roi_xy=None,
    show_vertices=True,
):
    """Draw vector map polylines and their sampled 20-point vertices in BEV."""
    _style_bev_axis(axis, bounds_xy, grid=True)
    _draw_ego_and_guides(axis, bounds_xy, occ_roi_xy=occ_roi_xy, show_rings=True)

    if vectors is None or len(vectors) == 0:
        axis.text(
            0.5,
            0.5,
            "0 polylines in frame / above threshold",
            transform=axis.transAxes,
            ha="center",
            va="center",
            color="#64748B",
            fontsize=9.5,
        )
        return 0, {}

    pts = _to_numpy(vectors.points)
    labels = _to_numpy(vectors.labels).astype(int)
    scores = _to_numpy(vectors.get("scores")) if hasattr(vectors, "get") else None
    if scores is None and hasattr(vectors, "scores"):
        scores = _to_numpy(vectors.scores)

    order = np.argsort(scores) if scores is not None else np.arange(len(pts))
    pts = pts[order]
    labels = labels[order]
    scores = scores[order] if scores is not None else None

    line_colors = []
    counts = {}
    for idx, cls_id in enumerate(labels):
        hex_color = MAP_COLORS[cls_id % len(MAP_COLORS)]
        conf = float(scores[idx]) if scores is not None else 1.0
        alpha = float(np.clip(0.50 + 0.48 * conf, 0.50, 0.98))
        line_colors.append(_hex_to_rgba(hex_color, alpha))
        if 0 <= cls_id < len(map_classes):
            name = map_classes[cls_id]
            counts[name] = counts.get(name, 0) + 1

    axis.add_collection(LineCollection(pts, colors=line_colors, linewidths=1.55, zorder=4))
    if show_vertices and len(pts):
        flat_xy = pts.reshape(-1, 2)
        vertex_colors = np.repeat(np.asarray(line_colors), pts.shape[1], axis=0)
        axis.scatter(flat_xy[:, 0], flat_xy[:, 1], s=5.0, c=vertex_colors, linewidths=0, zorder=5, rasterized=True)

    return len(pts), counts


def _format_counts(counts, max_items=4):
    if not counts:
        return "none"
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_items]
    text = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in ranked)
    if len(counts) > max_items:
        text += f" (+{len(counts) - max_items} cls)"
    return text


def _save_or_encode(figure, output_path=None):
    canvas = FigureCanvasAgg(figure)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(".tmp.png")
        figure.savefig(tmp, format="png")
        tmp.replace(output_path)
        figure.clear()
        return output_path
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())[..., :3].copy()
    figure.clear()
    return rgba


def render_detection_bev(
    *,
    gt_boxes,
    gt_labels,
    pred_boxes,
    pred_labels,
    pred_scores,
    bounds_xy=(-30.0, -30.0, 80.0, 30.0),
    points=None,
    score_thr=0.25,
    class_names=DETECTION_CLASSES,
    occ_roi_xy=None,
    header_meta="",
    output_path=None,
):
    """Render a dedicated full-range 2-row (GT vs Pred) 3D detection BEV figure."""
    figure = Figure(figsize=(12.4, 9.5), dpi=150, facecolor=_BG_COLOR)
    axes = figure.subplots(2, 1, sharex=True, sharey=True)
    figure.subplots_adjust(left=0.065, right=0.98, top=0.885, bottom=0.125, hspace=0.18)

    scores_np = _to_numpy(pred_scores)
    if pred_boxes is not None and scores_np is not None:
        keep = scores_np >= score_thr
        keep_t = torch.from_numpy(keep).to(pred_boxes.tensor.device)
        sel_boxes = pred_boxes[keep_t]
        sel_labels = _to_numpy(pred_labels)[keep] if pred_labels is not None else None
        sel_scores = scores_np[keep]
    else:
        sel_boxes, sel_labels, sel_scores = pred_boxes, pred_labels, scores_np

    n_gt, gt_counts = draw_detection_panel(
        axes[0],
        gt_boxes,
        labels=gt_labels,
        points=points,
        bounds_xy=bounds_xy,
        class_names=class_names,
        occ_roi_xy=occ_roi_xy,
        annotate_scores=False,
    )
    n_pred, pred_counts = draw_detection_panel(
        axes[1],
        sel_boxes,
        labels=sel_labels,
        scores=sel_scores,
        points=points,
        bounds_xy=bounds_xy,
        class_names=class_names,
        occ_roi_xy=occ_roi_xy,
        annotate_scores=True,
    )

    axes[0].set_title(
        f"Ground Truth · {n_gt} boxes",
        loc="left",
        fontsize=10.8,
        weight="bold",
        color=_TITLE_COLOR,
        pad=6,
    )
    axes[0].set_title(_format_counts(gt_counts), loc="right", fontsize=9.0, color=_SUBTITLE_COLOR, pad=6)

    axes[1].set_title(
        f"Prediction (≥{score_thr:g}) · {n_pred} boxes",
        loc="left",
        fontsize=10.8,
        weight="bold",
        color=_TITLE_COLOR,
        pad=6,
    )
    axes[1].set_title(_format_counts(pred_counts, max_items=3), loc="right", fontsize=9.0, color=_SUBTITLE_COLOR, pad=6)
    if sel_scores is not None and len(sel_scores):
        axes[1].text(
            0.988,
            0.965,
            f"mean {float(np.mean(sel_scores)):.2f} · max {float(np.max(sel_scores)):.2f}",
            transform=axes[1].transAxes,
            ha="right",
            va="top",
            fontsize=8.2,
            color=_SUBTITLE_COLOR,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=_SPINE_COLOR, linewidth=0.7, alpha=0.88),
            zorder=8,
        )
    axes[0].set_ylabel("Left y (m)", fontsize=9.5, color=_TITLE_COLOR)
    axes[1].set_ylabel("Left y (m)", fontsize=9.5, color=_TITLE_COLOR)
    axes[1].set_xlabel("Forward x (m)", fontsize=9.5, color=_TITLE_COLOR)

    xmin, ymin, xmax, ymax = bounds_xy
    figure.text(0.068, 0.946, "3D Object Detection · Full-Range BEV", fontsize=17, weight="bold", color=_TITLE_COLOR)
    subtitle = f"ROI X [{xmin:g}, {xmax:g}) m × Y [{ymin:g}, {ymax:g}) m"
    if header_meta:
        subtitle = f"{header_meta} · {subtitle}"
    figure.text(0.068, 0.913, subtitle, fontsize=9.5, color=_SUBTITLE_COLOR)

    present = set(gt_counts) | set(pred_counts)
    handles = [
        Patch(
            facecolor=_hex_to_rgba(DETECTION_COLORS[i % len(DETECTION_COLORS)], 0.35),
            edgecolor=DETECTION_COLORS[i % len(DETECTION_COLORS)],
            linewidth=1.2,
            label=name.replace("_", " "),
        )
        for i, name in enumerate(class_names)
        if not present or name in present
    ]
    if points is not None and len(_to_numpy(points)):
        handles.append(Line2D([], [], marker=".", linestyle="none", color=POINT_COLOR, label="LiDAR"))
    if occ_roi_xy is not None:
        handles.append(Line2D([], [], linestyle="--", color="#7F92AA", linewidth=1.0, label="Near-field OCC ROI"))
    if handles:
        figure.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.52, 0.022),
            ncol=min(7, len(handles)),
            frameon=False,
            fontsize=8.5,
        )
    return _save_or_encode(figure, output_path)


def render_vector_map_bev(
    *,
    gt_vectors,
    pred_vectors,
    bounds_xy=(-30.0, -30.0, 80.0, 30.0),
    score_thr=0.25,
    map_classes=MAP_CLASSES,
    occ_roi_xy=None,
    header_meta="",
    output_path=None,
):
    """Render a dedicated full-range 2-row (GT vs Pred) online vector map BEV figure."""
    figure = Figure(figsize=(12.4, 9.3), dpi=150, facecolor=_BG_COLOR)
    axes = figure.subplots(2, 1, sharex=True, sharey=True)
    figure.subplots_adjust(left=0.065, right=0.98, top=0.885, bottom=0.115, hspace=0.18)

    selected = pred_vectors
    if pred_vectors is not None and hasattr(pred_vectors, "scores"):
        selected = pred_vectors[pred_vectors.scores >= score_thr]

    n_gt, gt_counts = draw_map_panel(
        axes[0], gt_vectors, bounds_xy=bounds_xy, map_classes=map_classes, occ_roi_xy=occ_roi_xy
    )
    n_pred, pred_counts = draw_map_panel(
        axes[1], selected, bounds_xy=bounds_xy, map_classes=map_classes, occ_roi_xy=occ_roi_xy
    )

    axes[0].set_title(
        f"Ground Truth · {n_gt} polylines",
        loc="left",
        fontsize=10.8,
        weight="bold",
        color=_TITLE_COLOR,
        pad=6,
    )
    axes[0].set_title(_format_counts(gt_counts), loc="right", fontsize=9.0, color=_SUBTITLE_COLOR, pad=6)
    axes[1].set_title(
        f"Prediction (score ≥ {score_thr:g}) · {n_pred} polylines",
        loc="left",
        fontsize=10.8,
        weight="bold",
        color=_TITLE_COLOR,
        pad=6,
    )
    axes[1].set_title(_format_counts(pred_counts), loc="right", fontsize=9.0, color=_SUBTITLE_COLOR, pad=6)
    axes[0].set_ylabel("Left y (m)", fontsize=9.5, color=_TITLE_COLOR)
    axes[1].set_ylabel("Left y (m)", fontsize=9.5, color=_TITLE_COLOR)
    axes[1].set_xlabel("Forward x (m)", fontsize=9.5, color=_TITLE_COLOR)

    xmin, ymin, xmax, ymax = bounds_xy
    figure.text(0.068, 0.946, "Online Vector Map · Full-Range BEV", fontsize=17, weight="bold", color=_TITLE_COLOR)
    subtitle = f"ROI X [{xmin:g}, {xmax:g}) m × Y [{ymin:g}, {ymax:g}) m"
    if header_meta:
        subtitle = f"{header_meta} · {subtitle}"
    figure.text(0.068, 0.913, subtitle, fontsize=9.5, color=_SUBTITLE_COLOR)

    handles = [
        Line2D([], [], color=color, marker="o", markersize=3.5, linewidth=1.8, label=name.replace("_", " "))
        for color, name in zip(MAP_COLORS, map_classes)
    ]
    if occ_roi_xy is not None:
        handles.append(Line2D([], [], linestyle="--", color="#7F92AA", linewidth=1.0, label="Near-field OCC ROI"))
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.022),
        ncol=len(handles),
        frameon=False,
        fontsize=9,
    )
    return _save_or_encode(figure, output_path)


def render_occupancy_bev(
    *,
    occ_gt,
    occ_pred,
    grid_range,
    class_groups=None,
    num_classes=None,
    free_class=0,
    active_blocks_info="",
    header_meta="",
    output_path=None,
):
    """Render a 4-panel semantic occupancy review: GT top view, Pred top view, spatial error map, and X-Z corridor."""
    gt = _to_numpy(occ_gt)
    pred = _to_numpy(occ_pred)
    if gt.shape != pred.shape:
        raise ValueError(f"Mismatched occupancy shapes: GT {gt.shape} vs Pred {pred.shape}.")
    inferred_classes = len(class_groups) if class_groups is not None else (num_classes or int(max(gt[gt != 255].max(initial=0), pred.max(initial=0)) + 1))
    occ_names, occ_colors, resolved_free = resolve_occ_palette(
        class_groups, num_classes=inferred_classes, free_class=free_class
    )
    unobserved_id = len(occ_names) - 1
    valid = gt != 255
    gt_top = top_occupancy(gt, valid, unobserved_id, free_class=resolved_free)
    pred_top = top_occupancy(pred, valid, unobserved_id, free_class=resolved_free)
    err_top = occupancy_error_surface(
        gt_top, pred_top, unobserved_id=unobserved_id, free_class=resolved_free, class_names=occ_names
    )
    stats = occupancy_frame_stats(gt, pred, num_classes=unobserved_id, free_class=resolved_free)

    xmin, ymin, zmin, xmax, ymax, zmax = map(float, grid_range)
    bounds_xy = (xmin, ymin, xmax, ymax)
    gt_xz = corridor_profile_xz(gt, valid, (ymin, ymax), num_classes=unobserved_id, free_class=resolved_free)
    pred_xz = corridor_profile_xz(pred, valid, (ymin, ymax), num_classes=unobserved_id, free_class=resolved_free)

    figure = Figure(figsize=(14.8, 8.8), dpi=150, facecolor=_BG_COLOR)
    grid = figure.add_gridspec(2, 2, left=0.058, right=0.978, top=0.865, bottom=0.165, wspace=0.14, hspace=0.25)
    ax_gt = figure.add_subplot(grid[0, 0])
    ax_pred = figure.add_subplot(grid[1, 0], sharex=ax_gt, sharey=ax_gt)
    ax_err = figure.add_subplot(grid[0, 1], sharex=ax_gt, sharey=ax_gt)
    xz_spec = GridSpecFromSubplotSpec(2, 1, subplot_spec=grid[1, 1], hspace=0.34)
    ax_xz_gt = figure.add_subplot(xz_spec[0, 0])
    ax_xz_pred = figure.add_subplot(xz_spec[1, 0], sharex=ax_xz_gt, sharey=ax_xz_gt)

    cmap_occ = ListedColormap(occ_colors)
    cmap_err = ListedColormap(ERROR_COLORS)

    pred_title = "Prediction · Top Semantic Surface (X–Y)"
    if active_blocks_info:
        pred_title += f" · {active_blocks_info}"
    for axis, surface, title in (
        (ax_gt, gt_top, "Ground Truth · Top Semantic Surface (X–Y)"),
        (ax_pred, pred_top, pred_title),
    ):
        axis.imshow(
            surface.T,
            extent=(xmin, xmax, ymin, ymax),
            origin="lower",
            interpolation="nearest",
            cmap=cmap_occ,
            vmin=-0.5,
            vmax=len(occ_colors) - 0.5,
        )
        _style_bev_axis(axis, bounds_xy, grid=False)
        _draw_ego_and_guides(axis, bounds_xy, show_rings=False)
        axis.set_title(title, loc="left", fontsize=10.5, weight="bold", color=_TITLE_COLOR, pad=6)
        axis.set_ylabel("Left y (m)", fontsize=9, color=_TITLE_COLOR)
    ax_pred.set_xlabel("Forward x (m)", fontsize=9, color=_TITLE_COLOR)

    ax_err.imshow(
        err_top.T,
        extent=(xmin, xmax, ymin, ymax),
        origin="lower",
        interpolation="nearest",
        cmap=cmap_err,
        vmin=-0.5,
        vmax=len(ERROR_COLORS) - 0.5,
    )
    _style_bev_axis(ax_err, bounds_xy, grid=False)
    _draw_ego_and_guides(ax_err, bounds_xy, show_rings=False)
    badge = []
    if np.isfinite(stats["fg_iou"]):
        badge.append(f"FG-IoU {stats['fg_iou'] * 100:.1f}%")
    if np.isfinite(stats["fg_recall"]):
        badge.append(f"Recall {stats['fg_recall'] * 100:.1f}%")
    if np.isfinite(stats["sem_acc"]):
        badge.append(f"Cls {stats['sem_acc'] * 100:.1f}%")
    ax_err.set_title(
        "Top-Surface Agreement / Error",
        loc="left",
        fontsize=10.5,
        weight="bold",
        color=_TITLE_COLOR,
        pad=6,
    )
    if badge:
        ax_err.set_title(" · ".join(badge), loc="right", fontsize=8.6, color=_SUBTITLE_COLOR, pad=6)

    for axis, prof, label in (
        (ax_xz_gt, gt_xz, "GT Corridor Height Profile (|y| ≤ 2.4 m)"),
        (ax_xz_pred, pred_xz, "Pred Corridor Height Profile (|y| ≤ 2.4 m)"),
    ):
        axis.imshow(
            prof.T,
            extent=(xmin, xmax, zmin, zmax),
            origin="lower",
            interpolation="nearest",
            aspect="auto",
            cmap=cmap_occ,
            vmin=-0.5,
            vmax=len(occ_colors) - 0.5,
        )
        axis.axhline(0.0, color="#64748B", linewidth=0.65, linestyle="--", alpha=0.7)
        axis.axvline(0.0, color="#16263B", linewidth=0.75, linestyle=":", alpha=0.75)
        axis.set_xlim(xmin, xmax)
        axis.set_ylim(zmin, zmax)
        axis.tick_params(labelsize=7.5, colors="#4F6078", length=2, color=_SPINE_COLOR, pad=2)
        for spine in axis.spines.values():
            spine.set_color(_SPINE_COLOR)
            spine.set_linewidth(0.85)
        axis.set_ylabel("Z (m)", fontsize=8.5, color=_TITLE_COLOR)
        axis.set_title(label, loc="left", fontsize=9.2, weight="bold", color=_TITLE_COLOR, pad=3)
    ax_xz_pred.set_xlabel("Forward x (m)", fontsize=9, color=_TITLE_COLOR)

    nx, ny, nz = gt.shape
    voxel_dx = (xmax - xmin) / max(nx, 1)
    figure.text(0.058, 0.942, "3D Semantic Occupancy · BEV & Corridor Profile", fontsize=17, weight="bold", color=_TITLE_COLOR)
    subtitle = (
        f"Grid {nx}×{ny}×{nz} ({voxel_dx:.2g} m) · "
        f"X [{xmin:g}, {xmax:g}) m × Y [{ymin:g}, {ymax:g}) m × Z [{zmin:g}, {zmax:g}) m"
    )
    if header_meta:
        subtitle = f"{header_meta} · {subtitle}"
    figure.text(0.058, 0.908, subtitle, fontsize=9.5, color=_SUBTITLE_COLOR)

    present_occ = np.unique(np.concatenate((gt_top.ravel(), pred_top.ravel(), gt_xz.ravel(), pred_xz.ravel())))
    occ_handles = [Patch(facecolor=occ_colors[i], edgecolor="#CBD5E1", linewidth=0.6, label=occ_names[i]) for i in present_occ]
    err_handles = [
        Patch(facecolor=ERROR_COLORS[i], edgecolor="#CBD5E1", linewidth=0.6, label=ERROR_NAMES[i])
        for i in (1, 2, 3, 4, 5)
    ]
    if occ_handles:
        figure.legend(
            handles=occ_handles,
            loc="lower center",
            bbox_to_anchor=(0.33, 0.022),
            ncol=min(6, len(occ_handles)),
            frameon=False,
            fontsize=8,
            title="Semantic classes",
            title_fontsize=8,
        )
    figure.legend(
        handles=err_handles,
        loc="lower center",
        bbox_to_anchor=(0.81, 0.024),
        ncol=3,
        frameon=False,
        fontsize=7.8,
        title="Agreement / error legend",
        title_fontsize=8,
    )
    return _save_or_encode(figure, output_path)


def render_multitask_bev(
    *,
    detection=None,
    vector_map=None,
    occupancy=None,
    points=None,
    score_thr=0.25,
    header_meta="",
    output_path=None,
):
    """Render an aligned 2 x K overview of all enabled task heads, each keeping its native physical ROI."""
    columns = []
    if detection is not None:
        columns.append(("det", detection))
    if vector_map is not None:
        columns.append(("map", vector_map))
    if occupancy is not None:
        columns.append(("occ", occupancy))
    if not columns:
        raise ValueError("At least one task head output is required to render a BEV overview.")

    ncols = len(columns)
    figure = Figure(figsize=(5.4 * ncols + 1.2, 8.2), dpi=145, facecolor=_BG_COLOR)
    # Use sharex='col', sharey='col' so each task keeps its own native metric bounds!
    axes = figure.subplots(2, ncols, sharex="col", sharey="col", squeeze=False)
    figure.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.17, wspace=0.18, hspace=0.24)

    occ_roi_xy = None
    if occupancy is not None:
        gr = occupancy["grid_range"]
        occ_roi_xy = (float(gr[0]), float(gr[1]), float(gr[3]), float(gr[4]))

    det_handles = []
    map_handles = []
    occ_handles = []

    for col, (kind, payload) in enumerate(columns):
        ax_top, ax_bot = axes[0, col], axes[1, col]
        if kind == "det":
            bounds_xy = payload["bounds_xy"]
            class_names = payload.get("class_names", DETECTION_CLASSES)
            pred_boxes = payload["pred_boxes"]
            pred_labels = payload.get("pred_labels")
            scores_np = _to_numpy(payload.get("pred_scores"))
            if pred_boxes is not None and scores_np is not None:
                keep = scores_np >= score_thr
                pred_boxes = pred_boxes[torch.from_numpy(keep).to(pred_boxes.tensor.device)]
                pred_labels = _to_numpy(pred_labels)[keep] if pred_labels is not None else None
                scores_np = scores_np[keep]
            n_gt, gt_c = draw_detection_panel(
                ax_top,
                payload["gt_boxes"],
                labels=payload.get("gt_labels"),
                points=points,
                bounds_xy=bounds_xy,
                class_names=class_names,
                occ_roi_xy=occ_roi_xy,
            )
            n_pr, pr_c = draw_detection_panel(
                ax_bot,
                pred_boxes,
                labels=pred_labels,
                scores=scores_np,
                points=points,
                bounds_xy=bounds_xy,
                class_names=class_names,
                occ_roi_xy=occ_roi_xy,
            )
            ax_top.set_title(f"3D Detection · GT ({n_gt})", loc="left", fontsize=11, weight="bold", color=_TITLE_COLOR, pad=7)
            ax_bot.set_title(
                f"3D Detection · Pred ≥{score_thr:g} ({n_pr})", loc="left", fontsize=11, weight="bold", color=_TITLE_COLOR, pad=7
            )
            present = set(gt_c) | set(pr_c)
            det_handles = [
                Patch(
                    facecolor=_hex_to_rgba(DETECTION_COLORS[i % len(DETECTION_COLORS)], 0.4),
                    edgecolor=DETECTION_COLORS[i % len(DETECTION_COLORS)],
                    label=name.replace("_", " "),
                )
                for i, name in enumerate(class_names)
                if name in present
            ][:5]
        elif kind == "map":
            bounds_xy = payload["bounds_xy"]
            map_classes = payload.get("map_classes", MAP_CLASSES)
            pred_vec = payload["pred_vectors"]
            if pred_vec is not None and hasattr(pred_vec, "scores"):
                pred_vec = pred_vec[pred_vec.scores >= score_thr]
            n_gt, _ = draw_map_panel(
                ax_top, payload["gt_vectors"], bounds_xy=bounds_xy, map_classes=map_classes, occ_roi_xy=occ_roi_xy
            )
            n_pr, _ = draw_map_panel(
                ax_bot, pred_vec, bounds_xy=bounds_xy, map_classes=map_classes, occ_roi_xy=occ_roi_xy
            )
            ax_top.set_title(f"Vector Map · GT ({n_gt})", loc="left", fontsize=11, weight="bold", color=_TITLE_COLOR, pad=7)
            ax_bot.set_title(
                f"Vector Map · Pred ≥{score_thr:g} ({n_pr})", loc="left", fontsize=11, weight="bold", color=_TITLE_COLOR, pad=7
            )
            map_handles = [
                Line2D([], [], color=c, linewidth=1.8, label=n.replace("_", " "))
                for c, n in zip(MAP_COLORS, map_classes)
            ]
        elif kind == "occ":
            gt = _to_numpy(payload["occ_gt"])
            pred = _to_numpy(payload["occ_pred"])
            gr = tuple(map(float, payload["grid_range"]))
            bounds_xy = (gr[0], gr[1], gr[3], gr[4])
            class_groups = payload.get("class_groups")
            inferred = len(class_groups) if class_groups is not None else (payload.get("num_classes") or 18)
            occ_names, occ_colors, resolved_free = resolve_occ_palette(
                class_groups, num_classes=inferred, free_class=payload.get("free_class", 0)
            )
            unobserved_id = len(occ_names) - 1
            valid = gt != 255
            gt_top = top_occupancy(gt, valid, unobserved_id, free_class=resolved_free)
            pr_top = top_occupancy(pred, valid, unobserved_id, free_class=resolved_free)
            stats = occupancy_frame_stats(gt, pred, num_classes=unobserved_id, free_class=resolved_free)
            cmap = ListedColormap(occ_colors)
            for axis, surf in ((ax_top, gt_top), (ax_bot, pr_top)):
                axis.imshow(
                    surf.T,
                    extent=(bounds_xy[0], bounds_xy[2], bounds_xy[1], bounds_xy[3]),
                    origin="lower",
                    interpolation="nearest",
                    cmap=cmap,
                    vmin=-0.5,
                    vmax=len(occ_colors) - 0.5,
                )
                _style_bev_axis(axis, bounds_xy, grid=False)
                _draw_ego_and_guides(axis, bounds_xy, show_rings=False)
            fg_str = f" · FG-IoU {stats['fg_iou'] * 100:.1f}%" if np.isfinite(stats["fg_iou"]) else ""
            ax_top.set_title("Semantic OCC · GT Top View", loc="left", fontsize=11, weight="bold", color=_TITLE_COLOR, pad=7)
            ax_bot.set_title(
                f"Semantic OCC · Pred Top View{fg_str}", loc="left", fontsize=11, weight="bold", color=_TITLE_COLOR, pad=7
            )
            present = np.unique(np.concatenate((gt_top.ravel(), pr_top.ravel())))
            occ_handles = [
                Patch(facecolor=occ_colors[i], edgecolor="#CBD5E1", linewidth=0.5, label=occ_names[i]) for i in present
            ][:8]
        ax_bot.set_xlabel("Forward x (m)", fontsize=9, color=_TITLE_COLOR)

    axes[0, 0].set_ylabel("Ground Truth\nLeft y (m)", fontsize=9.5, color=_TITLE_COLOR)
    axes[1, 0].set_ylabel("Prediction\nLeft y (m)", fontsize=9.5, color=_TITLE_COLOR)

    figure.text(0.06, 0.935, "Multi-Task BEV Prediction Overview", fontsize=18, weight="bold", color=_TITLE_COLOR)
    subtitle = f"Native task ROIs preserved · score threshold ≥ {score_thr:g}"
    if header_meta:
        subtitle = f"{header_meta} · {subtitle}"
    figure.text(0.06, 0.896, subtitle, fontsize=9.5, color=_SUBTITLE_COLOR)

    top_handles = [*det_handles, *map_handles]
    if top_handles:
        figure.legend(
            handles=top_handles,
            loc="lower center",
            bbox_to_anchor=(0.52, 0.082 if occ_handles else 0.03),
            ncol=min(8, len(top_handles)),
            frameon=False,
            fontsize=8.2,
        )
    if occ_handles:
        figure.legend(
            handles=occ_handles,
            loc="lower center",
            bbox_to_anchor=(0.52, 0.018),
            ncol=min(8, len(occ_handles)),
            frameon=False,
            fontsize=8,
        )
    return _save_or_encode(figure, output_path)
