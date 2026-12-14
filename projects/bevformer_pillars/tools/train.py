"""Train the BEV perception model with MMEngine."""

from drivelab.engine.runner_cli import train
from projects.bevformer_pillars.engine.task_runner import BEVTaskRunner


def main(argv=None):
    return train(BEVTaskRunner, argv, project="bevformer_pillars", description=__doc__)


if __name__ == "__main__":
    main()
