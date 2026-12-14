"""Train the sparse camera perception model with MMEngine."""

from drivelab.engine.runner_cli import train
from projects.sparse_camera.engine.task_runner import SparseTaskRunner


def main(argv=None):
    return train(SparseTaskRunner, argv, project="sparse_camera", description=__doc__)


if __name__ == "__main__":
    main()
