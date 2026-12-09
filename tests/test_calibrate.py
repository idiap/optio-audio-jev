# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Temperature calibration (optio/calibrate.py): fitting on synthetic over- / under-confident predictions, storage
with runs and exports, and application to the readout logits."""
import json

import numpy as np
import pytest
import torch

from optio.calibrate import calibrate_rows, nll, score_soft_target, write_temperature
from optio.model import load_config
from optio.readouts import apply_temperature


def _choice_rows(scale, n=2000, k=4, seed=0):
    """True logits z ~ N(0, 1) per option, gold ~ softmax(z); the model reports scale * z (scale > 1: over-confident)."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        z = rng.normal(size=k) * 2
        p = np.exp(z - z.max()); p /= p.sum()
        gold = int(rng.choice(k, p=p))
        zm = scale * z
        rows.append({"primitive": "choice", "gold": gold, "logp": (zm - np.log(np.exp(zm).sum())).tolist()})
    return rows


def _noul_rows(scale, n=2000, seed=1):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n) * 2
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    return [{"primitive": "noul", "gold": float(g), "logit": float(scale * x)} for g, x in zip(y, z)]


@pytest.mark.parametrize("scale", [3.0, 0.4])
def test_fit_recovers_temperature(scale):
    rows = _choice_rows(scale) + _noul_rows(scale)
    res = calibrate_rows(rows)
    for kind in ("choice", "noul"):
        assert res[kind]["T"] == pytest.approx(scale, rel=0.15)
        assert res[kind]["nll_after"] < res[kind]["nll_before"]
        assert res[kind]["ece_after"] < res[kind]["ece_before"]


def test_calibrated_model_keeps_t_near_one():
    res = calibrate_rows(_choice_rows(1.0))
    assert res["choice"]["T"] == pytest.approx(1.0, rel=0.1)


def test_score_target_and_nll():
    t = score_soft_target(0.625, 5)  # level 2.5 of 0..4
    assert t.tolist() == pytest.approx([0, 0, 0.5, 0.5, 0])
    rows = [{"primitive": "score", "gold": 3.5, "range": [1, 5], "logp": np.log([0.05, 0.05, 0.4, 0.4, 0.1]).tolist()}]
    assert nll(rows, "score", 1.0) == pytest.approx(-np.log(0.4))


def test_apply_temperature_keeps_answers():
    o = {"choice": torch.tensor([[2.0, -1.0, 0.5]]), "noul": torch.tensor([1.5]), "score": torch.tensor([[0.1, 0.9]])}
    t = apply_temperature(o, {"choice": 2.0, "noul": 0.5})
    assert torch.allclose(t["choice"], o["choice"] / 2) and torch.allclose(t["noul"], o["noul"] * 2)
    assert t["score"] is o["score"]  # no temperature for score
    assert t["choice"].argmax() == o["choice"].argmax() and (t["noul"] > 0) == (o["noul"] > 0)
    assert apply_temperature(o, None) is o


def test_storage_run_and_export(tmp_path):
    run = tmp_path / "run"; run.mkdir()
    (run / "config.json").write_text(json.dumps({"backbone": "qwen2-audio", "readout": "optio"}))
    assert "temperature" not in load_config(run)
    write_temperature(run, {"choice": 1.7})
    assert load_config(run)["temperature"] == {"choice": 1.7}

    exp = tmp_path / "export"; exp.mkdir()
    rc = {"format": 1, "readout": "optio", "backbone": "qwen3-omni", "base_model": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
          "weights": "lora", "lora": {"r": 16, "alpha": 32, "dropout": 0.05}, "optio": {"rank": 64, "layout": "inline"}}
    (exp / "readout_config.json").write_text(json.dumps(rc))
    write_temperature(exp, {"noul": 0.8, "score": 1.2})
    cfg = load_config(exp)
    assert cfg["temperature"] == {"noul": 0.8, "score": 1.2} and cfg["opt_rank"] == 64  # other fields kept

    with pytest.raises(SystemExit):
        write_temperature(tmp_path, {"choice": 1.0})  # neither a run nor an export


def test_separable_validation_set_is_not_calibrated(tmp_path):
    # every yes / no answer right and confident: the NLL keeps falling as T -> 0, no temperature is fitted
    rows = [{"primitive": "noul", "logit": 6.0 + i % 3, "gold": 1.0} for i in range(30)]
    rows += [{"primitive": "noul", "logit": -6.0 - i % 3, "gold": 0.0} for i in range(30)]
    res = calibrate_rows(rows)
    assert res["noul"]["T"] is None and "uncalibrated" in res["noul"]["skipped"]
    run = tmp_path / "run"; run.mkdir(); (run / "config.json").write_text("{}")
    write_temperature(run, {"noul": 2.0})
    write_temperature(run, {})
    assert not (run / "temperature.json").exists()
