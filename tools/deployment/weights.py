"""Extract a CPU state dict without optimizer, scheduler or training logs."""

import argparse
from pathlib import Path

import torch

from drivelab.deployment.checkpoint import read_weights


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    state = read_weights(args.checkpoint)
    if not isinstance(state, dict) or not state or not all(torch.is_tensor(value) for value in state.values()):
        parser.error("Expected a non-empty model state dict containing tensors.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(state, stream)


if __name__ == "__main__":
    main()
