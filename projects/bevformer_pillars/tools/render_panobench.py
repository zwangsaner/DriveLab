"""Render fixed validation frame per-task BEV visuals and 3D GLBs from a DriveTaskLab checkpoint."""

import argparse
from pathlib import Path

import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.registry import DATASETS, METRICS, MODELS, TRANSFORMS, init_default_scope
from mmengine.runner import load_checkpoint

from drivelab.visualization.bev_vis import (
    DEFAULT_BOX_COLOR as BOX_COLOR,
)
from drivelab.visualization.bev_vis import (
    DETECTION_CLASSES,
    MAP_COLORS,
    POINT_COLOR,
    render_detection_bev,
    render_multitask_bev,
    render_occupancy_bev,
    render_vector_map_bev,
    resolve_occ_palette,
    top_occupancy,
)
from drivelab.visualization.bev_vis import (
    PANOBENCH_OCC_COLORS as OCC_COLORS,
)
from drivelab.visualization.bev_vis import (
    PANOBENCH_OCC_NAMES as OCC_NAMES,
)
from drivelab.visualization.vis_3d_cam import (
    extract_multiview_images,
    render_camera_projections,
    write_multitask_glb,
)
from projects.bevformer_pillars.datasets.map_data import MAP_CLASSES
from projects.bevformer_pillars.engine.task_runner import configure_task_data

__all__ = ["BOX_COLOR", "MAP_COLORS", "OCC_COLORS", "OCC_NAMES", "POINT_COLOR", "main", "top_occupancy"]


def _bounds_xy(values):
    seq = [float(v) for v in (values.tolist() if hasattr(values, "tolist") else values)]
    return (seq[0], seq[1], seq[3], seq[4])


def _write_bev_figures(
    output_target: Path,
    *,
    det_payload,
    map_payload,
    occ_payload,
    points,
    score_thr: float,
    header_meta: str,
    write_per_task: bool,
):
    occ_roi_xy = None
    if occ_payload is not None:
        gr = occ_payload["grid_range"]
        occ_roi_xy = (float(gr[0]), float(gr[1]), float(gr[3]), float(gr[4]))

    if write_per_task:
        output_target.mkdir(parents=True, exist_ok=True)
        if det_payload is not None:
            render_detection_bev(
                **det_payload,
                points=points,
                score_thr=score_thr,
                occ_roi_xy=occ_roi_xy,
                header_meta=header_meta,
                output_path=output_target / "detection_bev.png",
            )
        if map_payload is not None:
            render_vector_map_bev(
                **map_payload,
                score_thr=score_thr,
                occ_roi_xy=occ_roi_xy,
                header_meta=header_meta,
                output_path=output_target / "vector_map_bev.png",
            )
        if occ_payload is not None:
            render_occupancy_bev(
                **occ_payload,
                header_meta=header_meta,
                output_path=output_target / "occupancy_bev.png",
            )
        if sum(p is not None for p in (det_payload, map_payload, occ_payload)) >= 2:
            render_multitask_bev(
                detection=det_payload,
                vector_map=map_payload,
                occupancy=occ_payload,
                points=points,
                score_thr=score_thr,
                header_meta=header_meta,
                output_path=output_target / "multitask_bev.png",
            )
    else:
        render_multitask_bev(
            detection=det_payload,
            vector_map=map_payload,
            occupancy=occ_payload,
            points=points,
            score_thr=score_thr,
            header_meta=header_meta,
            output_path=output_target,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--score", type=float, default=0.25)
    parser.add_argument("--label")
    parser.add_argument(
        "--object3d",
        action="store_true",
        help="Write reference/prediction GLBs and per-task BEV PNGs in the output directory",
    )
    parser.add_argument(
        "--per-task",
        action="store_true",
        help="Write separate detection/map/occupancy BEV PNGs into the output directory",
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
    has_det = cfg.model.get("bbox_head") is not None
    has_map = cfg.model.get("map_head") is not None
    has_occ = cfg.model.get("occ_head") is not None
    if has_det:
        record["eval_ann_info"] = dataset.parse_ann_info(record)
    frame = dataset[0]
    model = MODELS.build(cfg.model).eval()
    load_checkpoint(model, str(args.checkpoint), map_location="cpu", strict=True)
    with torch.inference_mode():
        pred = model.test_step(pseudo_collate([frame]))[0]

    points = frame["inputs"]["points"].numpy() if "points" in frame["inputs"] else None
    images_rgb = extract_multiview_images(frame, 0)
    header_meta = f"{args.label or args.checkpoint.name} · Frame {str(pred.token)[:8]}"

    det_payload = None
    ground_boxes = None
    if has_det and hasattr(pred, "pred_instances_3d"):
        ann = frame["data_samples"].eval_ann_info or {}
        ground_boxes = ann.get("gt_bboxes_3d")
        gt_labels = ann.get("gt_labels_3d")
        coder = getattr(model.bbox_head, "bbox_coder", None)
        det_range = getattr(coder, "post_center_range", None) or cfg.get(
            "point_cloud_range", (-30.0, -30.0, -1.0, 80.0, 30.0, 5.4)
        )
        det = pred.pred_instances_3d
        det_payload = dict(
            gt_boxes=ground_boxes,
            gt_labels=gt_labels,
            pred_boxes=det.bboxes_3d,
            pred_labels=getattr(det, "labels_3d", None),
            pred_scores=getattr(det, "scores_3d", None),
            bounds_xy=_bounds_xy(det_range),
            class_names=tuple(dataset.metainfo.get("classes", DETECTION_CLASSES)),
        )

    map_payload = None
    map_gt = None
    if has_map and hasattr(pred, "pred_map_vectors"):
        map_cfg = next(
            c for c in cfg.val_evaluator if getattr(c.type, "__name__", str(c.type)).endswith("VectorMapMetric")
        )
        map_metric = METRICS.build(map_cfg)
        res = map_metric.targets.annotations(pred.metainfo)
        map_gt = res[0] if isinstance(res, tuple) else res
        b = map_metric.targets.patch.bounds
        map_payload = dict(
            gt_vectors=map_gt,
            pred_vectors=pred.pred_map_vectors,
            bounds_xy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
            map_classes=MAP_CLASSES,
        )

    occ_payload = None
    occ_gt = None
    occ_names, occ_colors, free_class = OCC_NAMES, OCC_COLORS, 0
    if has_occ and hasattr(pred, "pred_occ_semantics"):
        occ_loader = TRANSFORMS.build(cfg.occ_target)
        occ_gt = occ_loader.annotations(pred.metainfo).numpy()
        class_groups = getattr(occ_loader, "class_groups", None)
        num_classes = cfg.model.occ_head.get("num_classes", 18)
        free_class = cfg.model.occ_head.get("free_class", 0 if class_groups is not None else 17)
        occ_names, occ_colors, free_class = resolve_occ_palette(
            class_groups, num_classes=num_classes, free_class=free_class
        )
        grid_range = pred.get("occ_grid_range") or occ_loader.output_grid_range
        occ_payload = dict(
            occ_gt=occ_gt,
            occ_pred=pred.pred_occ_semantics.numpy(),
            grid_range=grid_range,
            class_groups=class_groups,
            num_classes=num_classes,
            free_class=free_class,
        )

    if args.object3d:
        args.output.mkdir(parents=True, exist_ok=True)
        _write_bev_figures(
            args.output,
            det_payload=det_payload,
            map_payload=map_payload,
            occ_payload=occ_payload,
            points=points,
            score_thr=args.score,
            header_meta=header_meta,
            write_per_task=True,
        )
        if images_rgb is not None:
            render_camera_projections(
                images_rgb=images_rgb,
                metainfo=pred.metainfo,
                detection=det_payload,
                vector_map=map_payload,
                occupancy=occ_payload,
                score_thr=args.score,
                header_meta=header_meta,
                output_path=args.output / "camera_projection.png",
            )
        det_keep = pred.pred_instances_3d.scores_3d >= args.score if has_det else None
        det_pred = pred.pred_instances_3d.bboxes_3d[det_keep] if has_det else None
        det_pred_labels = pred.pred_instances_3d.labels_3d[det_keep] if has_det else None
        map_pred = pred.pred_map_vectors[pred.pred_map_vectors.scores >= args.score] if has_map else None
        occ_pred = pred.pred_occ_semantics.numpy() if has_occ else None
        valid = (occ_gt != 255) if occ_gt is not None else None
        occ_bounds = occ_payload["grid_range"] if occ_payload is not None else None
        layers = (
            ("ground_truth.glb", ground_boxes, det_payload["gt_labels"] if det_payload else None, map_gt, occ_gt),
            ("prediction.glb", det_pred, det_pred_labels, map_pred, occ_pred),
        )
        for filename, boxes, b_labels, lines, labels in layers:
            write_multitask_glb(
                args.output / filename,
                points=points,
                boxes=boxes,
                box_labels=b_labels,
                class_names=det_payload["class_names"] if det_payload else DETECTION_CLASSES,
                det_bounds_xy=det_payload["bounds_xy"] if det_payload else None,
                vectors=lines,
                map_bounds_xy=map_payload["bounds_xy"] if map_payload else None,
                occ_labels=labels,
                occ_valid=valid,
                occ_bounds=occ_bounds,
                occ_colors=occ_colors,
                occ_names=occ_names,
                free_class=free_class,
                images_rgb=images_rgb,
                metainfo=pred.metainfo,
                sample_token=pred.token,
            )
    else:
        _write_bev_figures(
            args.output,
            det_payload=det_payload,
            map_payload=map_payload,
            occ_payload=occ_payload,
            points=points,
            score_thr=args.score,
            header_meta=header_meta,
            write_per_task=args.per_task or args.output.suffix == "",
        )
    print(args.output)


if __name__ == "__main__":
    main()
