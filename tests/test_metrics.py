# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from optio.metrics import choice_metrics, noul_metrics, score_metrics


def test_choice_acc():
    assert choice_metrics([1, 2, 3, 0], [1, 2, 0, 0])["acc"] == 75.0


def test_noul_perfect_and_rates():
    m = noul_metrics([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    assert m["acc"] == 100 and m["eer"] == 0 and m["auc"] == 1.0
    m = noul_metrics([0.9, 0.4, 0.6, 0.1], [1, 1, 0, 0])
    assert m["fpr"] == 50 and m["fnr"] == 50


def test_score_metrics():
    g = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    m = score_metrics(g + 0.4, g)
    assert np.isclose(m["mae"], 0.4) and np.isclose(m["norm_mae"], 0.1) and np.isclose(m["pearson"], 1)


def test_metrics_of_a_manifest_mixing_types():
    from optio.evaluate import main_metric, metrics_from_rows
    rows = [{"primitive": "choice", "pred": 1, "gold": 1, "probs": [0.2, 0.8]},
            {"primitive": "choice", "pred": 0, "gold": 1, "probs": [0.6, 0.4]},
            {"primitive": "noul", "p_true": 0.9, "gold": 1.0},
            {"primitive": "noul", "p_true": 0.2, "gold": 0.0},
            {"primitive": "score", "pred": 1.0, "gold": 1.0, "range": [1, 5]},
            {"primitive": "score", "pred": 3.1, "gold": 3.0, "range": [1, 5]},
            {"primitive": "score", "pred": 4.8, "gold": 5.0, "range": [1, 5]}]
    m = metrics_from_rows(rows)
    assert m["choice"]["acc"] == 50 and m["choice"]["n"] == 2 and m["noul"]["acc"] == 100 and m["score"]["n"] == 3
    assert np.isclose(main_metric(m), np.mean([50, 100, 100 * m["score"]["pearson"]]))
    assert metrics_from_rows(rows[:2])["acc"] == 50  # one type: unchanged format
