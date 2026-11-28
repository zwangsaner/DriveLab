# Copyright (c) OpenMMLab. All rights reserved.
from pathlib import Path

import cv2
import numpy as np
import torch
from mmcv.transforms import BaseTransform
from shapely.affinity import affine_transform
from shapely.geometry import LineString, Polygon, box
from shapely.ops import linemerge, unary_union
from shapely.strtree import STRtree

from mmdet3d.datasets.transforms import Pack3DDetInputs
from mmdet3d.registry import TRANSFORMS
from mmengine.fileio import load
from mmengine.structures import InstanceData, PixelData

from ..geometry.frames import keyframe_bev2ego
from ..geometry.grid import cell_indices, metric_axis

MAP_CLASSES = ("divider", "ped_crossing", "boundary")


def resample_line(xy, count):
    """Interpolate along arc length, including both endpoints."""
    xy = np.asarray(xy, dtype=np.float64)
    lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    xy = xy[np.r_[True, lengths > 0]]
    dist = np.r_[0.0, np.cumsum(lengths[lengths > 0])]
    steps = np.linspace(0.0, dist[-1], count)
    return np.stack([np.interp(steps, dist, col) for col in xy.T], axis=1).astype(
        np.float32
    )


def _affine(geom, matrix):
    return affine_transform(geom, [*matrix[0, :2], *matrix[1, :2], *matrix[:2, 2]])


def _lines(geom):
    if geom.is_empty:
        return
    if geom.geom_type == "MultiLineString":
        geom = linemerge(geom)
    if geom.geom_type in ("LineString", "LinearRing"):
        if geom.length > 1e-5:
            yield geom
    elif hasattr(geom, "geoms"):
        for part in geom.geoms:
            yield from _lines(part)


class _CityMap:
    """Index nuScenes lines and polygons for one city."""

    def __init__(self, path):
        tables = load(str(path))
        nodes = {r["token"]: (r["x"], r["y"]) for r in tables["node"]}
        lines = {r["token"]: r["node_tokens"] for r in tables["line"]}
        polygons = {r["token"]: r for r in tables["polygon"]}
        self.layers = []
        for names in (
            ("road_divider", "lane_divider"),
            ("ped_crossing",),
            ("road_segment", "lane"),
        ):
            geometries = []
            for name in names:
                for record in tables[name]:
                    if "line_token" in record:
                        ids = lines[record["line_token"]]
                        if len(ids) < 2:
                            continue
                        geom = LineString([nodes[i] for i in ids])
                    else:
                        poly = polygons[record["polygon_token"]]
                        shell = [nodes[i] for i in poly["exterior_node_tokens"]]
                        if len(shell) < 3:
                            continue
                        holes = [
                            [nodes[i] for i in hole["node_tokens"]]
                            for hole in poly["holes"]
                            if len(hole["node_tokens"]) >= 3
                        ]
                        geom = Polygon(shell, holes)
                        if not geom.is_valid:
                            geom = geom.buffer(0)
                    if not geom.is_empty:
                        geometries.append(geom)
            self.layers.append((geometries, STRtree(geometries)))

    def clipped_lines(self, world_patch, world_to_local, local_patch):
        for label, (geometries, tree) in enumerate(self.layers):
            hits = tree.query(world_patch)
            # Shapely 1 returns geometries; Shapely 2 returns their indices.
            if len(hits) and isinstance(hits[0], np.integer):
                hits = [geometries[i] for i in hits]
            hits = [g for g in hits if g.intersects(world_patch)]
            if not hits:
                continue
            # Take real polygon boundaries before cropping. Otherwise a crop
            # through a road interior would create a fictitious map edge.
            lines = hits if label == 0 else [unary_union(hits).boundary]
            for line in lines:
                local = _affine(line, world_to_local).intersection(local_patch)
                for part in _lines(local):
                    yield label, np.asarray(part.coords)[:, :2]


@TRANSFORMS.register_module()
class LoadNuScenesMapVectors(BaseTransform):
    """Build map targets in the augmented keyframe BEV coordinates."""

    def __init__(
        self,
        data_root,
        point_cloud_range,
        num_points=20,
        version="v1.0-trainval",
        bev_grid_range=None,
        bev_shape=None,
    ):
        self.root = Path(data_root)
        self.version = version
        self.num_points = num_points
        x, y, _, xmax, ymax, _ = point_cloud_range
        self.patch = box(x, y, xmax, ymax)
        self.bev_grid_range = bev_grid_range
        self.bev_shape = bev_shape
        self._locations = None
        self._cities = {}

    def _location(self, sample):
        if sample.get("map_location"):
            return sample["map_location"]
        if self._locations is None:
            folder = self.root / self.version
            logs = {r["token"]: r["location"] for r in load(str(folder / "log.json"))}
            scenes = {
                r["token"]: logs[r["log_token"]]
                for r in load(str(folder / "scene.json"))
            }
            self._locations = {
                r["token"]: scenes[r["scene_token"]]
                for r in load(str(folder / "sample.json"))
            }
        return self._locations[sample["token"]]

    def annotations(self, sample):
        location = self._location(sample)
        if location not in self._cities:
            self._cities[location] = _CityMap(
                self.root / "maps" / "expansion" / f"{location}.json"
            )
        pose = np.asarray(sample["ego2global"]) @ keyframe_bev2ego(sample)
        # A map vertex supplies world XY. Intersect its vertical line with
        # the local BEV z=0 plane, including the vehicle's pitch and roll.
        xy = np.ix_([0, 1, 3], [0, 1, 3])
        local_to_world = pose[xy]
        aug = np.asarray(sample.get("lidar_aug_matrix", np.eye(4)))
        world_to_local = aug[xy] @ np.linalg.inv(local_to_world)
        world_patch = _affine(self.patch, np.linalg.inv(world_to_local))
        labels, points, closed = [], [], []
        mask = None
        if self.bev_shape is not None:
            nx, ny = self.bev_shape
            mask = np.zeros((ny, nx), dtype=np.uint8)
            bounds = np.asarray(self.bev_grid_range)
            edges = [
                metric_axis(bounds[i], n, upper=bounds[i + 3])
                for i, n in enumerate((nx, ny))
            ]
        for label, vertices in self._cities[location].clipped_lines(
            world_patch, world_to_local, self.patch
        ):
            labels.append(label)
            points.append(resample_line(vertices, self.num_points))
            closed.append(np.allclose(vertices[0], vertices[-1], rtol=0.0, atol=1e-5))
            if mask is not None:
                # Match the precision of the vector labels, retaining every
                # vertex of the clipped curve. OpenCV clips segments to the
                # canvas, including those ending on the excluded upper edge.
                pixels = cell_indices(vertices.astype(np.float32), edges)
                cv2.polylines(mask, [pixels.astype(np.int32)], False, 1, 1)
        gt = InstanceData(
            points=torch.from_numpy(
                np.asarray(points, dtype=np.float32).reshape(-1, self.num_points, 2)
            ),
            labels=torch.tensor(labels, dtype=torch.long),
            closed=torch.tensor(closed, dtype=torch.bool),
        )
        return gt, mask

    def transform(self, results):
        results["gt_map_vectors"], results["gt_map_mask"] = self.annotations(results)
        return results


@TRANSFORMS.register_module()
class PackMapDetInputs(Pack3DDetInputs):
    def pack_single_results(self, results):
        packed = super().pack_single_results(results)
        sample = packed["data_samples"]
        if "gt_occ_semantics" in results:
            sample.gt_occ_semantics = results["gt_occ_semantics"]
        if "gt_map_vectors" in results:
            sample.gt_map_vectors = results["gt_map_vectors"]
            if results["gt_map_mask"] is not None:
                sample.gt_map_mask = PixelData(
                    data=torch.from_numpy(results["gt_map_mask"][None])
                )
        # The stock packer prioritizes image metadata over nested LiDAR
        # metadata when both modalities are present.
        lidar = results.get("lidar_points", {})
        if "lidar2ego" in lidar:
            sample.set_metainfo(dict(lidar2ego=lidar["lidar2ego"]))
        return packed
