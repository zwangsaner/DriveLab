import numpy as np
import pytest
import torch

from drivelab.deployment.checkpoint import read_weights
from tools.deployment.weights import main


def test_extract_weights_never_overwrites_original(tmp_path):
    snapshot = tmp_path / "train.pth"
    output = tmp_path / "deploy" / "network.pth"
    state = {"weight": torch.arange(8)}
    meta = {"dataset_meta": {"classes": np.array(["car", "pedestrian"])}}
    torch.save({"state_dict": state, "optimizer": {"step": 3}, "meta": meta}, snapshot)
    main([str(snapshot), str(output)])
    assert set(read_weights(output)) == {"weight"}
    torch.testing.assert_close(read_weights(output)["weight"], state["weight"])
    original = snapshot.read_bytes()
    with pytest.raises(FileExistsError):
        main([str(snapshot), str(snapshot)])
    assert snapshot.read_bytes() == original


def test_onnx_export_and_cpu_comparison(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from drivelab.deployment.onnx import export_and_verify

    graph = torch.nn.Linear(3, 2)
    path = tmp_path / "model.onnx"
    tensor = torch.tensor([[1.0, 2.0, 3.0]])
    result = export_and_verify(graph, {"x": tensor}, ["scores"], path)
    assert path.is_file() and result["scores"].shape == (1, 2)
