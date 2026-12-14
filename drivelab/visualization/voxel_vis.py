"""Shared lighting and orthographic comparison of semantic voxel surfaces."""

from __future__ import annotations

from itertools import product
from typing import NamedTuple

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

from .bev_vis import _filter_boxes_in_roi, _hex_to_rgba, _save_or_encode, _to_numpy, occupancy_frame_stats

BOX_EDGES = np.array(
    [
        [0, 3],
        [3, 7],
        [7, 4],
        [4, 0],
        [1, 2],
        [2, 6],
        [6, 5],
        [5, 1],
        [0, 1],
        [3, 2],
        [7, 6],
        [4, 5],
    ],
    dtype=np.int64,
)

VOXEL_BOX_COLOR = "#FFDA75"
_EGO = "#57CEFF"
_TEXT = "#F0F5FC"
_SUBTLE = "#A5B6CB"
_CANVAS = "#0B1421"
_PANEL = "#111F30"


class FaceBatch(NamedTuple):
    quads: np.ndarray
    classes: np.ndarray
    light: np.ndarray
    normal: np.ndarray


def _corner_light(padded, cells, axis, direction, offsets):
    """Occlusion at a corner comes from its three neighbours outside the exposed face."""
    air = cells + 1
    air[:, axis] += direction
    along, across = (axis + 1) % 3, (axis + 2) % 3
    level = np.empty((len(cells), 4), dtype=np.uint8)
    # Work a corner at a time to avoid materializing a full-grid adjacency tensor.
    for corner, offset in enumerate(offsets):
        side = air.copy()
        side[:, along] += 2 * offset[along] - 1
        other = air.copy()
        other[:, across] += 2 * offset[across] - 1
        a = padded[tuple(side.T)]
        b = padded[tuple(other.T)]
        diagonal = padded[tuple((side + other - air).T)]
        level[:, corner] = np.where(a & b, 3, a.astype(np.uint8) + b + diagonal)
    # Linear intensities for the two vertical sides and the horizontal faces.
    intensity = (176, 103, 255)[axis] if axis != 2 or direction > 0 else 72
    return np.rint(intensity * np.array([1.0, 0.78, 0.58, 0.40])[level]).astype(np.uint8)


def voxel_surface(labels, valid, bounds, *, free_class=0):
    """Build native, outward-facing quads shared by the PNG and the interactive GLB."""
    labels = np.asarray(labels)
    occupied = np.asarray(valid, dtype=bool) & (labels >= 0) & (labels != 255) & (labels != free_class)
    padded = np.pad(occupied, 1)
    lower, upper = np.asarray(bounds, dtype=np.float64).reshape(2, 3)
    pitch = (upper - lower) / labels.shape
    core = [slice(1, size + 1) for size in labels.shape]
    batches = []
    for axis, size in enumerate(labels.shape):
        for direction in (-1, 1):
            neighbor = core.copy()
            neighbor[axis] = slice(1 + direction, 1 + direction + size)
            cells = np.argwhere(occupied & ~padded[tuple(neighbor)])
            if not len(cells):
                continue
            offset = np.zeros((4, 3), dtype=np.int8)
            offset[:, axis] = int(direction > 0)
            offset[:, (axis + 1) % 3] = (0, 1, 1, 0)
            offset[:, (axis + 2) % 3] = (0, 0, 1, 1)
            if direction < 0:
                offset = offset[::-1]
            normal = np.zeros(3, dtype=np.int8)
            normal[axis] = direction
            quads = lower + (cells[:, None, :] + offset) * pitch
            light = _corner_light(padded, cells, axis, direction, offset)
            batches.append(FaceBatch(quads, labels[tuple(cells.T)], light, normal))
    return batches


def metric_grid(bounds_xy, spacing=10.0):
    """Reference lines in metres on the ego ground plane."""
    xmin, ymin, xmax, ymax = map(float, bounds_xy)
    lines = []
    for x in np.arange(np.ceil(xmin / spacing) * spacing, xmax + 1e-5, spacing):
        lines.append([[x, ymin, 0.0], [x, ymax, 0.0]])
    for y in np.arange(np.ceil(ymin / spacing) * spacing, ymax + 1e-5, spacing):
        lines.append([[xmin, y, 0.0], [xmax, y, 0.0]])
    return np.asarray(lines, dtype=np.float32).reshape(-1, 2, 3)


def _draw_reference(axis, roi, view):
    xmin, ymin, xmax, ymax = roi
    corners = np.array([[xmin, ymin, 0], [xmax, ymin, 0], [xmax, ymax, 0], [xmin, ymax, 0]])
    axis.add_patch(Polygon(corners @ view[:, :2], facecolor="#172C40", edgecolor="#426079", lw=0.8, zorder=0))
    for spacing, color, width in ((2, "#21394F", 0.38), (10, "#385167", 0.65)):
        grid = metric_grid(roi, spacing) @ view[:, :2]
        axis.add_collection(LineCollection(grid, colors=color, linewidths=width, zorder=0.1))
    for x in np.arange(np.ceil(xmin / 10) * 10, xmax + 1e-5, 10):
        anchor = np.array([x, ymin, 0]) @ view[:, :2]
        axis.annotate(
            f"{x:g} m",
            anchor,
            xytext=(2, -7),
            textcoords="offset points",
            va="top",
            ha="center",
            fontsize=8,
            color="#A7BDD3",
            zorder=0.2,
        )


def _draw_boxes(axis, boxes, view):
    if boxes is None or not len(boxes):
        return
    corners = _to_numpy(boxes.corners) @ view
    # The three edges adjacent to the far corner of a cuboid are hidden in an orthographic view.
    rear = corners[..., 2].argmin(axis=1)
    hidden = (BOX_EDGES[None] == rear[:, None, None]).any(axis=2)
    edges = corners[:, BOX_EDGES, :2]
    axis.add_collection(
        LineCollection(
            edges[hidden],
            colors=VOXEL_BOX_COLOR,
            linewidths=0.8,
            alpha=0.58,
            linestyles=(0, (3, 2)),
            zorder=3,
        )
    )
    axis.add_collection(LineCollection(edges[~hidden], colors="#152637", linewidths=2.2, alpha=0.72, zorder=4))
    axis.add_collection(LineCollection(edges[~hidden], colors=VOXEL_BOX_COLOR, linewidths=1.12, zorder=5))


def _draw_voxel_view(axis, surface, bounds, colors, boxes, view):
    lower, upper = np.asarray(bounds).reshape(2, 3)
    extent = np.array(list(product(*zip(lower, upper)))) @ view
    axis.set(
        xlim=(extent[:, 0].min() - 1.4, extent[:, 0].max() + 1.4),
        ylim=(extent[:, 1].min() - 1.0, extent[:, 1].max() + 1.0),
        aspect="equal",
        facecolor=_PANEL,
        xticks=[],
        yticks=[],
    )
    for spine in axis.spines.values():
        spine.set_color("#293C50")
    roi = (lower[0], lower[1], upper[0], upper[1])
    _draw_reference(axis, roi, view)
    faces, shades = [], []
    palette = np.array([_hex_to_rgba(color)[:3] for color in colors])
    for batch in surface:
        if batch.normal @ view[:, 2] <= 0:
            continue
        faces.append(batch.quads @ view)
        light = (batch.light.mean(axis=1) / 255.0) ** (1 / 2.2)
        shades.append(palette[batch.classes] * light[:, None])
    if faces:
        projected = np.concatenate(faces)
        order = projected[:, :, 2].mean(axis=1).argsort()
        rgb = np.concatenate(shades)[order]
        axis.add_collection(
            PolyCollection(
                projected[order, :, :2],
                facecolors=rgb,
                edgecolors=rgb * 0.88,
                linewidths=0.33,
                zorder=2,
            )
        )
    else:
        axis.text(0.5, 0.72, "No occupied voxels", transform=axis.transAxes, ha="center", color=_TEXT)

    if lower[0] <= 0 <= upper[0] and lower[1] <= 0 <= upper[1]:
        arrow = np.array([[1.8, 0, 0], [-0.65, 0.8, 0], [0, 0, 0], [-0.65, -0.8, 0]])
        axis.add_patch(Polygon(arrow @ view[:, :2], facecolor=_EGO, edgecolor="#C9F4FF", lw=0.9, zorder=6))
    boxes, _, _ = _filter_boxes_in_roi(boxes, bounds_xy=roi)
    _draw_boxes(axis, boxes, view)
    return len(boxes) if boxes is not None else None


def render_voxel_pair(output, gt, pred, bounds, names, colors, free_class, layers, header_meta, surfaces):
    """Compare truth and prediction at the same scale, including empty or sparse frames."""
    yaw, elevation = np.deg2rad([27, 38])
    right = np.array([np.cos(yaw), -np.sin(yaw), 0])
    up = np.array([np.sin(yaw) * np.sin(elevation), np.cos(yaw) * np.sin(elevation), np.cos(elevation)])
    view = np.column_stack((right, up, np.cross(right, up)))
    lower, upper = np.asarray(bounds).reshape(2, 3)
    pitch = (upper - lower) / gt.shape
    present = sorted({int(c) for surface in surfaces for batch in surface for c in np.unique(batch.classes)})
    handles = [Patch(facecolor=colors[i], label=names[i]) for i in present]
    if any(layer[0] is not None for layer in layers):
        handles.append(Patch(facecolor="none", edgecolor=VOXEL_BOX_COLOR, linewidth=1.3, label="3D boxes"))
    if lower[0] <= 0 <= upper[0] and lower[1] <= 0 <= upper[1]:
        handles.append(Line2D([], [], color=_EGO, marker=">", linestyle="none", label="Ego heading"))
    rows = 1 if len(handles) <= 10 else 2
    # Size the canvas from the physical projection, keeping space for text independent of aspect.
    span = (upper - lower) @ np.abs(view[:, :2]) + [2.8, 2.0]
    panel_height = float(np.clip(7.86 * span[1] / span[0], 3.8, 7.4))
    footer = 0.58 + (rows - 1) * 0.24
    height = panel_height + 1.33 + footer
    figure = Figure(figsize=(16.4, height), dpi=140, facecolor=_CANVAS)
    figure.text(0.022, 1 - 0.38 / height, "Semantic occupancy", fontsize=19.5, weight="bold", color=_TEXT)
    if header_meta:
        figure.text(0.023, 1 - 0.65 / height, header_meta, fontsize=10, color=_SUBTLE)
    stats = occupancy_frame_stats(gt, pred, num_classes=len(names) - 1, free_class=free_class)
    scale = f"{pitch[0]:g} m" if np.allclose(pitch, pitch[0]) else " × ".join(f"{v:g}" for v in pitch) + " m"
    summaries = [
        ("VOXEL SIZE", scale),
        ("FOREGROUND IoU", f"{stats['fg_iou']:.1%}" if np.isfinite(stats["fg_iou"]) else "—"),
        ("RECALL", f"{stats['fg_recall']:.1%}" if np.isfinite(stats["fg_recall"]) else "—"),
    ]
    for x, (label, value) in zip((0.67, 0.81, 0.976), summaries):
        figure.text(x, 1 - 0.3 / height, label, ha="right", fontsize=8.3, weight="bold", color=_SUBTLE)
        figure.text(x, 1 - 0.64 / height, value, ha="right", fontsize=15.5, weight="bold", color=_TEXT)
    figure.add_artist(
        Line2D([0.022, 0.978], [1 - 0.84 / height] * 2, transform=figure.transFigure, color="#30435A", lw=0.8)
    )

    valid = gt != 255
    for left, title, grid, layer, surface in zip(
        (0.022, 0.506), ("Ground truth", "Prediction"), (gt, pred), layers, surfaces
    ):
        axis = figure.add_axes([left, footer / height, 0.472, panel_height / height])
        num_boxes = _draw_voxel_view(axis, surface, bounds, colors, layer[0], view)
        count = np.count_nonzero(valid & (grid >= 0) & (grid < len(names) - 1) & (grid != free_class))
        info = f"{count:,} occupied voxels"
        if num_boxes is not None:
            info += f"    ·    {num_boxes} boxes"
        axis.set_title(title, loc="left", fontsize=12.5, weight="bold", color=_TEXT, pad=10)
        axis.set_title(info, loc="right", fontsize=9.4, color=_SUBTLE, pad=10)
    if handles:
        figure.legend(
            handles=handles,
            loc="center",
            bbox_to_anchor=(0.5, 0.5 * footer / height),
            ncol=int(np.ceil(len(handles) / rows)),
            frameon=False,
            fontsize=9.1,
            labelcolor=_TEXT,
            handlelength=1.05,
            handletextpad=0.6,
            columnspacing=1.45,
        )
    return _save_or_encode(figure, output)
