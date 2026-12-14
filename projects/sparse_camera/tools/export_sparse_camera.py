"""Export the B=1 three-task camera graph for MDC. Inputs are normalized RGB and edge-pixel projections."""

import argparse
from pathlib import Path

import torch
from mmengine.config import Config
from mmengine.registry import MODELS
from torch import nn

from drivelab.deployment.checkpoint import read_weights
from drivelab.deployment.onnx import export_and_verify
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


class CameraGraph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, projection, previous_p4, previous_projection):
        *queries, semantic, p4 = self.model.forward_deploy(images, projection, previous_p4, previous_projection)
        # ATC supports int32 class IDs. Leave the full nine-class logits on device.
        return (*queries, semantic.argmax(-1).int(), p4)


@torch.no_grad()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--smoke", action="store_true", help="Test graph conversion with untrained task heads")
    args = parser.parse_args(argv)
    torch.manual_seed(42)
    torch.set_num_threads(3)
    cfg = configure_task_data(Config.fromfile(args.config))
    if any(cfg.model.get(name) is None for name in ("bbox_head", "map_head", "occ_head")):
        parser.error("The MDC graph requires all three task heads.")
    # Checkpoints include these weights. A smoke export is fully synthetic and offline.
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
    export_and_verify(
        graph,
        dict(zip(INPUTS, inputs, strict=True)),
        OUTPUTS,
        args.output,
        threads=3,
        rtol=2e-4,
        atol=2e-4,
        label_tolerance={"block_labels": 1e-4},
    )


if __name__ == "__main__":
    main()
