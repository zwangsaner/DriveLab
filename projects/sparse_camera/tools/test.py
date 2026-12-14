"""Evaluate a sparse camera perception checkpoint with MMEngine."""

from drivelab.engine.runner_cli import evaluate
from projects.sparse_camera.engine.task_runner import SparseTaskRunner


def _prepare(parser, args, cfg):
    # Model parameters and initial locations are all included in the checkpoint.
    cfg.model.backbone_weights = None
    for name in ("bbox_head", "occ_head"):
        if cfg.model.get(name) is not None:
            cfg.model[name].prior_path = None
    return {}


def main(argv=None):
    return evaluate(SparseTaskRunner, argv, project="sparse_camera", description=__doc__, prepare=_prepare)


if __name__ == "__main__":
    main()
