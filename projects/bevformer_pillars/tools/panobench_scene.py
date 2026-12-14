"""Self-contained glTF scenes in metres for Trackio's 3D viewer."""

import numpy as np
import trimesh
from shapely.geometry import LineString, box

from drivelab.datasets.nuscenes.map_data import MAP_CLASSES, _lines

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
    ]
)


def voxel_faces(labels, valid, bounds):
    """Yield exterior quads and their class IDs on the native XYZ grid."""
    occupied = valid & (labels > 0) & (labels != 255)
    padded = np.pad(occupied, 1)
    lower, upper = np.asarray(bounds).reshape(2, 3)
    pitch = (upper - lower) / labels.shape
    core = [slice(1, size + 1) for size in labels.shape]
    for axis, size in enumerate(labels.shape):
        for direction in (-1, 1):
            neighbor = core.copy()
            neighbor[axis] = slice(1 + direction, 1 + direction + size)
            cells = np.argwhere(occupied & ~padded[tuple(neighbor)])
            offset = np.zeros((4, 3))
            offset[:, axis] = int(direction > 0)
            offset[:, (axis + 1) % 3] = (0, 1, 1, 0)
            offset[:, (axis + 2) % 3] = (0, 0, 1, 1)
            if direction < 0:
                offset = offset[::-1]
            yield lower + (cells[:, None, :] + offset) * pitch, labels[tuple(cells.T)]


def _gltf_xyz(xyz):
    # Convert ego Z-up into glTF Y-up, including the map and LiDAR layers.
    return xyz[..., [0, 2, 1]] * [1, 1, -1]


def _rgba(color, alpha=255):
    srgb = np.array([int(color[start : start + 2], 16) for start in (1, 3, 5)]) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return np.r_[np.rint(linear * 255), alpha].astype(np.uint8)


def _add_lines(scene, name, lines, color):
    if not lines:
        return
    lengths = [len(line) for line in lines]
    ends = np.cumsum([0, *lengths])
    entities = [trimesh.path.entities.Line(np.arange(start, end)) for start, end in zip(ends, ends[1:])]
    path = trimesh.path.Path3D(
        entities=entities,
        vertices=_gltf_xyz(np.concatenate(lines)),
        process=False,
        colors=np.tile(_rgba(color), (len(entities), 1)),
    )
    scene.add_geometry(path, geom_name=name)


def _unlit(tree):
    tree.setdefault("extensionsUsed", []).append("KHR_materials_unlit")
    for material in tree.get("materials", []):
        material.setdefault("extensions", {})["KHR_materials_unlit"] = {}


def write_scene(output, points, boxes, vectors, labels, valid, bounds, *, palette, sample):
    box_color, point_color, map_colors, occ_colors, names = palette
    lower, upper = np.asarray(bounds).reshape(2, 3)
    scene = trimesh.Scene(metadata=dict(frame=sample, ego_to_gltf="(x,y,z) -> (x,z,-y)", unit="m"))
    if points is not None and len(points):
        xyz = points[:, :3]
        xyz = xyz[((xyz >= lower) & (xyz < upper)).all(axis=1)]
        if len(xyz):
            scene.add_geometry(trimesh.points.PointCloud(_gltf_xyz(xyz), colors=_rgba(point_color)), geom_name="LiDAR")

    if boxes is not None and len(boxes):
        centres = boxes.gravity_center.numpy()[:, :2]
        keep = ((centres >= lower[:2]) & (centres < upper[:2])).all(axis=1)
        corners = boxes.corners.numpy()[keep]
        _add_lines(scene, "3D detection boxes", list(corners[:, BOX_EDGES].reshape(-1, 2, 3)), box_color)
    if vectors is not None and len(vectors):
        roi = box(lower[0], lower[1], upper[0], upper[1])
        for index, name in enumerate(MAP_CLASSES):
            parts = (
                part
                for points_xy in vectors.points[vectors.labels == index].numpy()
                for part in _lines(LineString(points_xy).intersection(roi))
            )
            lines = [np.pad(np.asarray(part.coords), ((0, 0), (0, 1))) for part in parts]
            _add_lines(scene, name, lines, map_colors[index])

    if labels is not None and valid is not None:
        surface_faces = list(voxel_faces(labels, valid, bounds))
        if surface_faces:
            quads, classes = map(np.concatenate, zip(*surface_faces))
            for category in np.unique(classes):
                vertices = _gltf_xyz(quads[classes == category].reshape(-1, 3))
                offsets = 4 * np.arange(len(vertices) // 4)[:, None, None]
                faces = (offsets + [[0, 1, 2], [0, 2, 3]]).reshape(-1, 3)
                material = trimesh.visual.material.PBRMaterial(
                    baseColorFactor=_rgba(occ_colors[category], alpha=155),
                    alphaMode="BLEND",
                    doubleSided=True,
                )
                mesh = trimesh.Trimesh(
                    vertices, faces, process=False, visual=trimesh.visual.TextureVisuals(material=material)
                )
                scene.add_geometry(mesh, geom_name=f"Occupancy · {names[category]}")

    temporary = output.with_suffix(".tmp.glb")
    temporary.write_bytes(trimesh.exchange.gltf.export_glb(scene, include_normals=False, tree_postprocessor=_unlit))
    temporary.replace(output)
