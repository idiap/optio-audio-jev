# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""The parts of optio.vllm that run without vLLM or a GPU: probabilities from option logits, engine arguments.
The model classes themselves are checked against the transformers path on a GPU (docs/serving.md)."""
import json

import numpy as np
import pytest
import torch

from optio.readouts import OptioHead, apply_temperature, masked_log_softmax
from optio.vllm import ARCHITECTURES, engine_args
from optio.vllm.engine import option_probs


@pytest.mark.parametrize("temperature", [None, {"choice": 1.7, "noul": 0.6, "score": 2.0}])
def test_option_probs_match_readout(temperature):
    """Same probabilities as OptioModel: OptioHead.pack -> apply_temperature -> masked softmax / sigmoid."""
    g = torch.Generator().manual_seed(0)
    for qtype, n in (("choice", 7), ("choice", 219), ("score", 5), ("score", 10), ("noul", 2)):
        z = torch.randn(1, n, generator=g) * 3
        o = apply_temperature(OptioHead.pack(z), temperature)
        nt = torch.tensor([n])
        if qtype == "noul":
            ref = float(torch.sigmoid(o["noul"])[0])
            assert option_probs(z[0].tolist(), qtype, temperature) == pytest.approx(ref, abs=1e-6)
        else:
            ref = masked_log_softmax(o[qtype], nt)[0].exp()[0, :n].numpy()
            np.testing.assert_allclose(option_probs(z[0].tolist(), qtype, temperature), ref, atol=1e-6)


def _export(tmp_path, **rc):
    (tmp_path / "readout_config.json").write_text(json.dumps({
        "format": 1, "name": "Optio-Test", "readout": "optio", "backbone": "qwen2-audio",
        "base_model": "Qwen/Qwen2-Audio-7B-Instruct", "optio": {"rank": 0, "layout": "inline"}, "weights": "full",
        **rc}))
    return tmp_path


def test_engine_args_full_export(tmp_path):
    cfg, kw = engine_args(str(_export(tmp_path)))
    assert kw["model"] == kw["tokenizer"] == str(tmp_path)
    assert kw["runner"] == "pooling" and kw["limit_mm_per_prompt"] == {"audio": 2}
    assert kw["hf_overrides"] == {"architectures": [ARCHITECTURES["qwen2-audio"]], "optio_path": str(tmp_path)}
    assert cfg["name"] == "Optio-Test"
    assert kw["max_model_len"] == 8192  # Qwen2-Audio reads at most 30 s
    _, kw = engine_args(str(_export(tmp_path, backbone="qwen3-omni", base_model="Qwen/Qwen3-Omni-30B-A3B-Instruct")))
    assert kw["max_model_len"] == 32768  # Qwen3-Omni: about 40 min of audio


def test_engine_args_rejects_jev_and_runs(tmp_path):
    with pytest.raises(ValueError, match="Optio readout"):
        engine_args(str(_export(tmp_path, readout="jev")))
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="exported model"):
        engine_args(str(run))


def _args(model, backend="auto", generate=False, prefix_cache=False):
    import argparse
    return argparse.Namespace(model=str(model), backend=backend, generate=generate, prefix_cache=prefix_cache)


def test_serve_backend_choice(tmp_path, monkeypatch):
    """optio-serve --backend auto: vLLM when installed and the model runs on it, unless generation or the prefix
    cache is asked for; an explicit backend is kept as given."""
    import optio.vllm
    from optio.server import choose_backend
    export = _export(tmp_path)
    monkeypatch.setattr(optio.vllm, "installed", lambda: True)
    assert choose_backend(_args(export)) == ("vllm", None)
    assert choose_backend(_args(export, generate=True))[0] == "transformers"
    assert choose_backend(_args(export, prefix_cache=True))[0] == "transformers"
    assert choose_backend(_args(export, backend="transformers")) == ("transformers", None)
    jev = tmp_path / "jev"
    jev.mkdir()
    backend, why = choose_backend(_args(_export(jev, readout="jev")))
    assert backend == "transformers" and "Optio readout" in why
    monkeypatch.setattr(optio.vllm, "installed", lambda: False)
    backend, why = choose_backend(_args(export))
    assert backend == "transformers" and "not installed" in why


@pytest.mark.parametrize("backbone", ["qwen2-audio", "qwen3-omni"])
def test_clips_match_transformers_frames(backbone):
    """Qwen3-Omni: the clips given to vLLM (which pads each clip up to a whole 160-sample frame) yield the frames that
    transformers computes for the clips of one question padded together; Qwen2-Audio: clips unchanged (up to 30 s)."""
    from transformers import WhisperFeatureExtractor

    from optio.vllm.engine import OptioVLLM
    cfg = {"name": "Optio-Test", "readout": "optio", "backbone": backbone, "optio": {"rank": 0, "layout": "inline"}}
    m = OptioVLLM(None, None, cfg)
    fe = WhisperFeatureExtractor(feature_size=128)
    rng = np.random.default_rng(0)
    for lens in ((115841,), (115890,), (160 * 700,), (115841, 75523), (75523, 115841), (75520, 115841)):
        xs = [rng.standard_normal(n).astype(np.float32) for n in lens]
        cs = m._clips([{"array": x, "sampling_rate": 16000} for x in xs])
        if backbone == "qwen2-audio":
            assert [len(c) for c in cs] == list(lens)
            continue
        ref = fe(xs, sampling_rate=16000, padding=True, truncation=False,  # as optio.backbone.collate
                 return_attention_mask=True)["attention_mask"].sum(1).tolist()
        assert [-(-len(c) // 160) for c in cs] == ref  # vLLM: frames of a clip padded up to a whole frame
