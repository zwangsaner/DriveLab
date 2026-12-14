"""Read model parameters from state dicts or MMEngine training snapshots."""

import numpy as np
import torch
from mmengine.logging import HistoryBuffer


def _history_statistic(cls, name):
    # MMEngine serializes these class methods as getattr(HistoryBuffer, name).
    if cls is not HistoryBuffer or name not in ("min", "max", "mean", "current"):
        raise ValueError("Unexpected checkpoint statistic.")
    return getattr(HistoryBuffer, name)


def read_weights(path):
    """Load a plain state dict or an MMEngine training checkpoint with its log buffers."""
    metadata = [
        HistoryBuffer,
        (_history_statistic, "builtins.getattr"),
        np.core.multiarray._reconstruct,
        np.core.multiarray.scalar,
        np.ndarray,
        np.dtype,
        # MMDetection3D can store the class names as a Unicode array in dataset_meta.
        *(type(np.dtype(t)) for t in (np.int32, np.int64, np.float32, np.float64, np.str_)),
    ]
    with torch.serialization.safe_globals(metadata):
        state = torch.load(path, map_location="cpu", weights_only=True)
    return state.get("state_dict", state)
