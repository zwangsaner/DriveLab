"""Export the B=1 three-task camera graph for MDC. Inputs are normalized RGB and edge-pixel projections."""

import argparse
from pathlib import Path

import numpy as np
import torch
from mmengine.config import Config
from mmengine.logging import HistoryBuffer
from mmengine.registry import MODELS
from torch import nn

from projects.sparse_camera.engine.task_runner import configure_task_data

CONFIG = Path(__file__).parents[1] / "configs" / "sparse_camera_r50_mdc610.py"
INPUTS = ["images", "projection", "previous_p4", "previous_projection"]
OUTPUTS = [
    "boxes",
    "box_logits",
    "quality",
    "line_logits",
    "line_xy",
    "block_centres",
    "presence",
    "block_labels",
    "next_p4",
]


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
        *(type(np.dtype(t)) for t in (np.int32, np.int64, np.float32, np.float64)),
    ]
    with torch.serialization.safe_globals(metadata):
        state = torch.load(path, map_location="cpu", weights_only=True)
    return state.get("state_dict", state)


class CameraGraph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, projection, previous_p4, previous_projection):
        *queries, semantic, p4 = self.model.forward_deploy(images, projection, previous_p4, previous_projection)
        # ATC supports int32 class IDs. Leave the full nine-class logits on device.
        return (*queries, semantic.argmax(-1).int(), p4)


@torch.no_grad()
def main():
    import onnx
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--smoke", action="store_true", help="Test graph conversion with untrained task heads")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(3)
    cfg = configure_task_data(Config.fromfile(args.config))
    if any(cfg.model.get(name) is None for name in ("bbox_head", "map_head", "occ_head")):
        parser.error("The MDC graph requires all three task heads.")
    if args.checkpoint:
        cfg.model.backbone_weights = None
        cfg.model.occ_head.prior_path = cfg.model.bbox_head.prior_path = None
    model = MODELS.build(cfg.model)
    if args.checkpoint:
        model.load_state_dict(read_weights(args.checkpoint), strict=True)
    else:
        print("Smoke test only. The task heads have not been trained.")
    graph = CameraGraph(model).eval()
    h, w = model.image_size
    projection = torch.tensor([[w / 128, 0.0, 0.0, w / 3], [0.0, h / 72, 0.0, h / 2], [0.0, 0.0, 0.0, 1.0]]).repeat(
        6, 1, 1
    )
    projection[:, 0, 3] += torch.arange(6) * 1.5
    inputs = (torch.randn(6, 3, h, w), projection, torch.randn(6, 128, h // 16, w // 16), projection.clone())
    expected = graph(*inputs)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    torch.onnx.export(graph, inputs, args.output, input_names=INPUTS, output_names=OUTPUTS, opset_version=17)
    onnx.checker.check_model(str(args.output))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    session = ort.InferenceSession(str(args.output), options, providers=["CPUExecutionProvider"])
    actual = session.run(OUTPUTS, dict(zip(INPUTS, [x.numpy() for x in inputs], strict=True)))
    for name, ref, pred in zip(OUTPUTS, expected, actual, strict=True):
        assert np.isfinite(pred).all()
        if name == "block_labels":
            disagreement = np.mean(pred != ref.numpy())
            print(name, pred.shape, "argmax disagreement", disagreement)
            if disagreement > 1e-4:
                raise ValueError("Too many occupancy ID mismatches.")
        else:
            np.testing.assert_allclose(pred, ref.numpy(), rtol=2e-4, atol=2e-4)
            print(name, pred.shape, "maximum absolute error", np.max(np.abs(pred - ref.numpy())))


if __name__ == "__main__":
    main()
