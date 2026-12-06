"""Render a fixed PanoBench validation frame from an ADTask checkpoint."""

import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.registry import DATASETS, METRICS, MODELS, TRANSFORMS, init_default_scope
from mmengine.runner import load_checkpoint

from bevformer_pillars.datasets.map_data import MAP_CLASSES
from bevformer_pillars.engine.task_runner import configure_task_data
from bevformer_pillars.tools.panobench_scene import write_scene

BOX_COLOR = "#007E8A"
POINT_COLOR = "#748296"
MAP_COLORS = ("#4B65BD", "#A9448F", "#BA661D")
OCC_NAMES = (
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
OCC_COLORS = (
    "#F1F4F7",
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


def _occ_palette(class_groups):
    if class_groups is None:
        return OCC_NAMES, OCC_COLORS
    names = tuple(name.replace("_", " ").capitalize() for name, _ in class_groups)
    colors = tuple(OCC_COLORS[labels[0]] for _, labels in class_groups)
    return (*names, OCC_NAMES[-1]), (*colors, OCC_COLORS[-1])


def top_occupancy(labels, valid, num_classes=len(OCC_NAMES) - 1):
    """Select the highest visible occupied voxel in each XY column."""
    surface = np.where(valid.any(axis=-1), 0, num_classes)
    for z in range(labels.shape[-1]):
        slab = labels[..., z]
        occupied = valid[..., z] & (slab > 0) & (slab < num_classes)
        np.copyto(surface, slab, where=occupied)
    return surface


def _draw_detection(axis, points, boxes):
    axis.scatter(points[:, 0], points[:, 1], s=0.35, c=POINT_COLOR, alpha=0.35, linewidths=0)
    if len(boxes):
        polygons = boxes.corners[:, [0, 3, 7, 4, 0], :2].numpy()
        axis.add_collection(LineCollection(polygons, colors=BOX_COLOR, linewidths=1.1))


def _draw_map(axis, vectors):
    colors = [MAP_COLORS[label] for label in vectors.labels.tolist()]
    axis.add_collection(LineCollection(vectors.points.numpy(), colors=colors, linewidths=1.3))


def _render(args, frame, pred, map_gt, occ_gt, occ_names, occ_colors):
    valid = occ_gt != 255
    occ_pred = pred.pred_occ_semantics.numpy()
    if occ_pred.shape != occ_gt.shape:
        raise ValueError(f"Mismatched prediction and target shapes: {occ_pred.shape}, {occ_gt.shape}.")
    surfaces = [top_occupancy(labels, valid, len(occ_names) - 1) for labels in (occ_gt, occ_pred)]
    xmin, ymin, _, xmax, ymax, _ = pred.occ_grid_range

    figure = Figure(figsize=(15, 7.7), dpi=145, facecolor="#F4F7FB")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3, sharex=True, sharey=True)
    figure.subplots_adjust(left=0.071, right=0.973, top=0.81, bottom=0.22, wspace=0.16, hspace=0.25)
    figure.text(0.071, 0.938, "BEV prediction review", fontsize=24, color="#17283E", weight="bold")
    figure.text(
        0.072,
        0.886,
        f"PanoBench-nuScenes · 0.2 m · {args.label or args.checkpoint.name} · Frame {pred.token[:8]}"
        f" · Box and line scores ≥ {args.score:g}",
        fontsize=10,
        color="#465771",
    )

    points = frame["inputs"]["points"].numpy()
    near = (points[:, 0] >= xmin) & (points[:, 0] < xmax) & (points[:, 1] >= ymin) & (points[:, 1] < ymax)
    ground_boxes = frame["data_samples"].eval_ann_info["gt_bboxes_3d"]
    det = pred.pred_instances_3d
    vectors = pred.pred_map_vectors
    selected_lines = vectors[vectors.scores >= args.score]
    _draw_detection(axes[0, 0], points[near], ground_boxes)
    _draw_detection(axes[1, 0], points[near], det.bboxes_3d[det.scores_3d >= args.score])
    _draw_map(axes[0, 1], map_gt)
    _draw_map(axes[1, 1], selected_lines)
    if len(selected_lines) == 0:
        axis = axes[1, 1]
        axis.text(
            0.5,
            0.5,
            "0 lines at this score",
            transform=axis.transAxes,
            ha="center",
            va="center",
            color="#53647A",
            fontsize=10,
        )
    for axis, surface in zip(axes[:, 2], surfaces):
        axis.imshow(
            surface.T,
            extent=(xmin, xmax, ymin, ymax),
            origin="lower",
            interpolation="nearest",
            cmap=ListedColormap(occ_colors),
            vmin=-0.5,
            vmax=len(occ_colors) - 0.5,
        )
    for axis, title in zip(axes[0], ("3D boxes", "Vector map", "Semantic occupancy · top view")):
        axis.set_title(title, loc="left", color="#17283E", fontsize=12, weight="bold", pad=9)
    for index, axis in enumerate(axes.flat):
        axis.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal", facecolor="white")
        axis.set_xticks(np.linspace(xmin, xmax, 5))
        axis.set_yticks(np.linspace(ymin, ymax, 3))
        axis.tick_params(labelsize=8, colors="#53647A", length=0, pad=4)
        if index % 3 != 2:
            axis.grid(color="#CDD8E5", linewidth=0.6, alpha=0.65)
        for spine in axis.spines.values():
            spine.set_color("#C6D2E0")
    axes[0, 0].set_ylabel("Ground truth\nLeft y (m)", color="#17283E", fontsize=10)
    axes[1, 0].set_ylabel("Prediction\nLeft y (m)", color="#17283E", fontsize=10)
    figure.text(0.52, 0.185, "Forward x (m)", ha="center", color="#53647A", fontsize=9)

    lines = [
        Line2D([], [], color=BOX_COLOR, label="3D box"),
        Line2D([], [], marker=".", linestyle="none", color=POINT_COLOR, label="LiDAR"),
    ]
    lines.extend(
        Line2D([], [], color=color, label=name.replace("_", " ")) for color, name in zip(MAP_COLORS, MAP_CLASSES)
    )
    figure.legend(handles=lines, loc="lower center", bbox_to_anchor=(0.52, 0.114), ncol=5, frameon=False, fontsize=9)
    markers = [Patch(color=occ_colors[i], label=occ_names[i]) for i in np.unique(surfaces)]
    figure.legend(
        handles=markers,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.025),
        ncol=min(8, len(markers)),
        frameon=False,
        fontsize=8,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.png")
    figure.savefig(temporary, format="png")
    temporary.replace(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--score", type=float, default=0.25)
    parser.add_argument("--label")
    parser.add_argument(
        "--object3d", action="store_true", help="Write reference and prediction GLBs in the output directory"
    )
    args = parser.parse_args()

    torch.set_num_threads(2)
    cfg = configure_task_data(Config.fromfile(args.config))
    init_default_scope(cfg.get("default_scope") or "mmengine")
    dataset = DATASETS.build(
        dict(cfg.val_dataloader.dataset, indices=[args.index], serialize_data=False, load_eval_anns=False)
    )
    # MMEngine selects the subset after initialization. Parse the selected labels before ToKeyEgo.
    record = dataset.data_list[0]
    record["eval_ann_info"] = dataset.parse_ann_info(record)
    frame = dataset[0]
    model = MODELS.build(cfg.model).eval()
    load_checkpoint(model, str(args.checkpoint), map_location="cpu", strict=True)
    with torch.inference_mode():
        pred = model.test_step(pseudo_collate([frame]))[0]
    map_cfg = next(c for c in cfg.val_evaluator if getattr(c.type, "__name__", str(c.type)).endswith("VectorMapMetric"))
    map_gt, _ = METRICS.build(map_cfg).targets.annotations(pred.metainfo)
    occ_loader = TRANSFORMS.build(cfg.occ_target)
    occ_gt = occ_loader.annotations(pred.metainfo).numpy()
    occ_names, occ_colors = _occ_palette(getattr(occ_loader, "class_groups", None))
    if args.object3d:
        args.output.mkdir(parents=True, exist_ok=True)
        det = pred.pred_instances_3d
        vectors = pred.pred_map_vectors
        valid = occ_gt != 255
        points = frame["inputs"]["points"].numpy()
        ground_boxes = frame["data_samples"].eval_ann_info["gt_bboxes_3d"]
        layers = (
            ("ground_truth.glb", ground_boxes, map_gt, occ_gt),
            (
                "prediction.glb",
                det.bboxes_3d[det.scores_3d >= args.score],
                vectors[vectors.scores >= args.score],
                pred.pred_occ_semantics.numpy(),
            ),
        )
        for filename, boxes, lines, labels in layers:
            write_scene(
                args.output / filename,
                points,
                boxes,
                lines,
                labels,
                valid,
                pred.occ_grid_range,
                palette=(BOX_COLOR, POINT_COLOR, MAP_COLORS, occ_colors, occ_names),
                sample=pred.token,
            )
    else:
        _render(args, frame, pred, map_gt, occ_gt, occ_names, occ_colors)
    print(args.output)


if __name__ == "__main__":
    main()
