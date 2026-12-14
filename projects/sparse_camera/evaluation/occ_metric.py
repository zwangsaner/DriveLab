from drivelab.evaluation.occ_metric import Occ3DMetric as BaseOccMetric


class Occ3DMetric(BaseOccMetric):
    """Sparse Camera uses a nine-class grid with free space at index zero."""

    def __init__(self, target, num_classes=9, free_class=0, report_foreground_recall=False, **kwargs):
        super().__init__(target, num_classes, free_class, report_foreground_recall, **kwargs)
