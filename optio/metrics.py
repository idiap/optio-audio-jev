# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Decision metrics: Choice accuracy, yes/no EER / AUC / Brier, Score MAE / Pearson / Spearman, and ECE."""
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, roc_curve


def ece(conf, correct, bins=15):
    """Expected calibration error (Guo et al. 2017) of top-1 confidence, equal-width bins."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def choice_metrics(pred, gold, probs=None):
    pred, gold = np.asarray(pred), np.asarray(gold)
    m = {"acc": float((pred == gold).mean() * 100)}
    if probs is not None:  # calibration (not in the paper's Table 2): multi-class Brier and ECE
        br = [sum((q - (k == g)) ** 2 for k, q in enumerate(p)) for p, g in zip(probs, gold)]
        m["brier"] = float(np.mean(br))
        m["ece"] = ece([max(p) for p in probs], pred == gold)
    return m


def eer(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2 * 100)


def noul_metrics(p_true, labels, thr=0.5):
    p, y = np.asarray(p_true, float), np.asarray(labels).astype(int)
    pred = (p >= thr).astype(int)
    neg, pos = y == 0, y == 1
    return {
        "acc": float((pred == y).mean() * 100),
        "eer": eer(p, y),
        "auc": float(roc_auc_score(y, p)),
        "brier": float(((p - y) ** 2).mean()),
        "ece": ece(np.maximum(p, 1 - p), pred == y),
        "fpr": float(pred[neg].mean() * 100) if neg.any() else float("nan"),
        "fnr": float((1 - pred[pos]).mean() * 100) if pos.any() else float("nan"),
    }


def score_metrics(pred, gold, lo=1.0, hi=5.0):
    """pred/gold on the native scale (e.g. MOS 1-5). Norm errors divide by (hi - lo)."""
    p, g = np.asarray(pred, float), np.asarray(gold, float)
    e = p - g
    mae, rmse = np.abs(e).mean(), np.sqrt((e ** 2).mean())
    return {"mae": float(mae), "rmse": float(rmse), "norm_mae": float(mae / (hi - lo)),
            "norm_rmse": float(rmse / (hi - lo)), "pearson": float(pearsonr(p, g)[0]),
            "spearman": float(spearmanr(p, g)[0])}
