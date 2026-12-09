# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""transformers pipeline("decision", ..., trust_remote_code=True) on an export folder, with a stand-in model (CPU)."""
import base64
import io
import json

import numpy as np
import pytest
import soundfile as sf
import torch
from transformers import pipeline

from optio import hf
from optio.api import OptioModel, SR

Q = {"speech": {"type": "noul", "instructions": "Is there speech?"},
     "scene": {"type": "choice", "instructions": "Where?", "criteria": {"park": "outdoors", "bus": None}}}


class Fake:
    """predict() of OptioModel without a backbone: records the clips it was given."""

    def __init__(self):
        self.bb, self.head, self.calls = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1), []

    def predict(self, clips, questions):
        self.calls.append([np.asarray(c) for c in clips])
        ans = {"speech": {"type": "noul", "noul": 0.9, "confidence": 0.8},
               "scene": {"type": "choice", "choice": "park", "probabilities": {"park": 0.7, "bus": 0.3},
                         "confidence": 0.4}}
        return {"answers": {k: ans[k] for k in questions}, "info": [], "warnings": []}


@pytest.fixture
def fake(monkeypatch):
    f = Fake()
    monkeypatch.setattr(OptioModel, "from_pretrained", classmethod(lambda cls, *a, **k: f))
    return f


def export_dir(tmp_path, full):
    (tmp_path / "readout_config.json").write_text(json.dumps({"base_model": "Qwen/Qwen3-Omni-30B-A3B-Instruct"}))
    if full:  # a full checkpoint keeps its own config (here a small Qwen2-Audio one)
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2_audio",
                                                          "architectures": ["Qwen2AudioForConditionalGeneration"]}))
    hf.write_hf_files(tmp_path)
    return tmp_path


@pytest.mark.parametrize("full", [False, True])
def test_pipeline_loads_and_answers(tmp_path, fake, full):
    (tmp_path / "m").mkdir()
    d = export_dir(tmp_path / "m", full)
    cfg = json.loads((d / "config.json").read_text())
    assert cfg["custom_pipelines"]["decision"]["impl"] == "optio_decision.OptioDecisionPipeline"
    assert cfg["model_type"] == ("qwen2_audio" if full else "optio")
    assert ("AutoConfig" in cfg["auto_map"]) != full

    decide = pipeline("decision", model=str(d), trust_remote_code=True, device="cpu")
    assert type(decide).__name__ == "OptioDecisionPipeline"
    x = np.random.default_rng(0).standard_normal(SR).astype(np.float32) * 0.1

    # the state itself: an array (16 kHz), a dict with its rate, a file
    out = decide({"state": x, "questions": Q})
    assert out == {"speech": {"type": "noul", "noul": 0.9, "confidence": 0.8},
                   "scene": {"type": "choice", "choice": "park", "probabilities": {"park": 0.7, "bus": 0.3},
                             "confidence": 0.4}}
    assert np.allclose(fake.calls[-1][0], x)
    decide({"state": {"array": np.repeat(x, 2), "sampling_rate": 2 * SR}, "questions": Q})
    assert len(fake.calls[-1][0]) == SR
    wav = tmp_path / "clip.wav"
    sf.write(wav, x, SR)
    decide({"state": str(wav), "questions": Q})
    assert np.allclose(fake.calls[-1][0], x, atol=1e-4)

    # System One: assets referenced by key, as base64 or a path; two clips; JSON text; a list of requests
    buf = io.BytesIO()
    sf.write(buf, x, SR, format="WAV")
    b64 = {"type": "audio", "format": "wav", "data_base64": base64.b64encode(buf.getvalue()).decode()}
    decide({"state": ["a", "b"], "questions": Q, "assets": {"a": b64, "b": str(wav)}})
    assert len(fake.calls[-1]) == 2
    out = decide(json.dumps({"state": "<clip>", "questions": {"speech": Q["speech"]}, "assets": {"<clip>": b64}}))
    assert list(out) == ["speech"]
    outs = decide([{"state": x, "questions": Q}, {"state": x, "questions": {"speech": Q["speech"]}}])
    assert [list(o) for o in outs] == [["speech", "scene"], ["speech"]]


def test_bad_request(tmp_path, fake):
    (tmp_path / "m").mkdir()
    decide = pipeline("decision", model=str(export_dir(tmp_path / "m", False)), trust_remote_code=True, device="cpu")
    with pytest.raises(ValueError):
        decide({"questions": Q})
