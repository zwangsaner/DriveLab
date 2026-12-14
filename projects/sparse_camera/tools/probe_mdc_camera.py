"""Export static MDC camera probes. Inputs and non-backbone weights are synthetic."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from projects.sparse_camera.models.encoders.sparse_camera import BACKBONES, CameraEncoder, ProjectAndSample, QueryAttention


class BlockPrediction(nn.Module):
    """Predict a centre, a presence logit and 4x4x4 semantic logits per slot."""

    def __init__(self):
        super().__init__()
        self.location = nn.Linear(128, 4)
        self.semantic = nn.Linear(128, 64 * 9)

    def forward(self, x):
        return self.location(x), self.semantic(x).reshape(-1, 64, 9)


def probes(depth=50, weights=None, *, encoder_only=False):
    encoder = CameraEncoder(depth, weights)
    images = torch.randn(6, 3, 256, 704)
    if weights is None and depth > 18:
        # Scale only synthetic residual paths by 1/sqrt(number of blocks). Without
        # learned BN statistics deep random stacks amplify FP32 rounding errors.
        stages = (encoder.stem[-1], encoder.layer2, encoder.layer3, encoder.layer4)
        scale = sum(map(len, stages)) ** -0.5
        for stage in stages:
            for block in stage:
                nn.init.constant_(getattr(block, "bn3", block.bn2).weight, scale)
    yield "encoder", encoder.eval(), {"images": images}, ["p3", "p4"]
    del encoder, images
    if encoder_only:
        return
    projection = torch.tensor([[350.0, 0, 352, 0], [0, 350, 128, 0], [0, 0, 1, 0]]).repeat(6, 1, 1)
    projection[:, 0, 3] = torch.arange(6) * 25.0
    for name, q, k, h, w in (
        ("det", 640, 8, 32, 88),
        ("map", 1280, 3, 16, 44),
        ("occ", 2560, 2, 16, 44),
        ("map_initial", 1280, 5, 16, 44),
    ):
        points = torch.randn(q, k, 4)
        points[..., 2] += 2
        points[..., 3] = 1
        points[0, :, 2] = 0
        inputs = dict(
            image=torch.randn(6, 128, h, w), projection=projection, points=points, logits=torch.randn(6, q, k)
        )
        yield f"sample_{name}", ProjectAndSample(), inputs, ["pooled"]
    yield "attention_det", QueryAttention(), {"queries": torch.randn(1, 640, 128)}, ["updated"]
    yield "attention_occ", QueryAttention(), {"queries": torch.randn(40, 64, 128)}, ["updated"]
    yield "blocks", BlockPrediction(), {"queries": torch.randn(2560, 128)}, ["locations", "semantics"]


@torch.no_grad()
def main():
    import onnx
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Destination for the ONNX files")
    parser.add_argument("--depth", type=int, choices=tuple(BACKBONES), default=50, help="ResNet depth (default 50)")
    parser.add_argument("--backbone-weights", type=Path, help="Local torchvision ResNet state dict including fc")
    parser.add_argument("--encoder-only", action="store_true", help="Export just the six-view encoder and neck")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    for name, model, inputs, outputs in probes(args.depth, args.backbone_weights, encoder_only=args.encoder_only):
        model.eval()
        path = args.directory / f"{name}.onnx"
        example = tuple(inputs.values())
        result = model(*example)
        expected = result if isinstance(result, tuple) else (result,)
        torch.onnx.export(model, example, path, input_names=list(inputs), output_names=outputs, opset_version=17)
        onnx.checker.check_model(str(path))
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        actual = session.run(outputs, {key: x.numpy() for key, x in inputs.items()})
        for key, ref, pred in zip(outputs, expected, actual, strict=True):
            assert np.isfinite(pred).all()
            np.testing.assert_allclose(pred, ref.numpy(), rtol=1e-4, atol=1e-4)
            if name.startswith("sample_"):
                np.testing.assert_array_equal(pred[0], 0.0)
            error = np.max(np.abs(pred - ref.numpy()))
            print(f"{name}/{key} {pred.shape} max_abs={error:.3g}", flush=True)


if __name__ == "__main__":
    main()
