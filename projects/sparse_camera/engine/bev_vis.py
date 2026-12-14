"""Compatibility exports for historical visualization scripts."""

from drivelab.visualization import bev_vis as _shared
from drivelab.visualization.bev_vis import *  # noqa: F401,F403


def resolve_occ_palette(class_groups=None, *, num_classes=9, free_class=0):
    return _shared.resolve_occ_palette(class_groups, num_classes=num_classes, free_class=free_class)


def corridor_profile_xz(labels, valid, y_bounds, *, corridor_half_width=2.4, num_classes=9, free_class=0):
    return _shared.corridor_profile_xz(
        labels, valid, y_bounds, corridor_half_width=corridor_half_width, num_classes=num_classes, free_class=free_class
    )
