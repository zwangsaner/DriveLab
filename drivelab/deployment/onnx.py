"""Static ONNX export and CPU verification for named model inputs and outputs."""

from pathlib import Path

import numpy as np
import torch


@torch.no_grad()
def export_and_verify(model, inputs, output_names, path, *, threads=2, rtol=1e-4, atol=1e-4, label_tolerance=None):
    """Return ONNX results after comparing them with PyTorch on the same inputs."""
    try:
        import onnx
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError("ONNX export needs onnx and onnxruntime. See docs/deployment.md.") from error

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    example = tuple(inputs.values())
    result = model(*example)
    expected = result if isinstance(result, (tuple, list)) else (result,)
    torch.onnx.export(model, example, path, input_names=list(inputs), output_names=output_names, opset_version=17)
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    actual = session.run(output_names, {key: value.cpu().numpy() for key, value in inputs.items()})
    for name, ref, pred in zip(output_names, expected, actual, strict=True):
        ref = ref.cpu().numpy()
        if pred.shape != ref.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid ONNX output {name} with shape {pred.shape}, expected {ref.shape}.")
        if name in (label_tolerance or {}):
            error = float(np.mean(pred != ref))
            if error > label_tolerance[name]:
                raise ValueError(f"{name} label disagreement {error:g} exceeds {label_tolerance[name]:g}")
            print(f"{name} {pred.shape} label_disagreement={error:.3g}")
        else:
            np.testing.assert_allclose(pred, ref, rtol=rtol, atol=atol, err_msg=name)
            print(f"{name} {pred.shape} max_abs={np.max(np.abs(pred - ref)):.3g}")
    return dict(zip(output_names, actual, strict=True))
