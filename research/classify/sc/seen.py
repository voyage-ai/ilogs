"""Seen-only selection metrics (user decision via auglinear-reports, 2026-12-22): no choice (pick, ensemble, source or
data ablation) may use the unseen datasets in any way, neither dev_unseen nor an AUC over all eval rows. Choices use
  seen_dev  AUC on the dev half of the eval rows whose dataset (license family) is in the category's training data
  cal       AUC on the calibration split of the training data (the only signal for PII, whose seen eval rows have no
            positives)
The rule for adding data: neither seen_dev nor cal drops by more than RULE_DROP points for either method, and at least
one of them rises.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RULE_DROP = 0.5


def auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


def seen_rows(fit, cal, ev):
    """Boolean mask of eval rows in the dev half whose dataset is in training (fit + cal)."""
    from sc.augx import dev_mask
    from sc.sources import license_family
    fams = {license_family(x) for x in pd.concat([fit, cal]).source.unique()}
    return dev_mask(ev) & ev.source.map(license_family).isin(fams).values

