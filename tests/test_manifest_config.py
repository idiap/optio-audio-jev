# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

import glob
import json

import pytest

from optio.data.manifest import check_row, read_manifest, write_manifest


def test_relative_audio_paths_resolve_against_the_manifest(tmp_path):
    write_manifest([{"id": "a", "primitive": "noul", "audio": "clips/a.flac", "question": "q?", "target": 1.0}],
                   tmp_path / "sub" / "m.jsonl")
    (r,) = read_manifest(tmp_path / "sub" / "m.jsonl")
    assert r["audio"] == [str(tmp_path / "sub" / "clips" / "a.flac")]


@pytest.mark.parametrize("row", [
    {"id": "a", "primitive": "choice", "audio": ["x"], "question": "q", "candidates": ["a", "b"], "target": 2},
    {"id": "a", "primitive": "score", "audio": ["x"], "question": "q", "levels": 11, "score_range": [1, 5], "target": 3},
    {"id": "a", "primitive": "maybe", "audio": ["x"], "question": "q", "target": 1},
])
def test_check_row_rejects_malformed_rows(row):
    with pytest.raises(ValueError):
        check_row(row)


def test_every_shipped_config_parses(monkeypatch):
    from optio.train import parse_cfg
    monkeypatch.setenv("OPTIO_DATA", "/data")
    monkeypatch.setenv("OPTIO_RUNS", "/runs")
    files = sorted(glob.glob("configs/paper/*/*.yaml"))
    assert len(files) == 16
    for f in files:
        cfg = parse_cfg(["--config", f])
        assert cfg["out"].startswith("/runs/") and cfg["readout"] in ("optio", "jev"), f
        if cfg["objective"] == "rlcd":
            assert cfg["init_weights"] == cfg["out"].replace("_rlcd", "_sft") + "/best_weights.pt", f


def test_unset_variable_is_an_error(tmp_path, monkeypatch):
    from optio.train import parse_cfg
    monkeypatch.delenv("OPTIO_DATA", raising=False)
    c = tmp_path / "c.yaml"
    c.write_text(json.dumps({"train": "$OPTIO_DATA/x.jsonl", "out": "/tmp/o"}))
    with pytest.raises(SystemExit):
        parse_cfg(["--config", str(c)])


def test_init_from_hub_id_kept_for_full_exports(tmp_path, monkeypatch):
    """Fine-tuning a full-weights export: a Hub id stays the base model id (not the local download folder)."""
    import json

    import optio.train as tr
    exp = tmp_path / "snapshot"; exp.mkdir()
    (exp / "readout_config.json").write_text(json.dumps(
        {"format": 1, "readout": "optio", "backbone": "qwen2-audio", "base_model": "Qwen/Qwen2-Audio-7B-Instruct",
         "weights": "full", "optio": {"rank": 0, "layout": "inline"}}))
    monkeypatch.setattr(tr, "resolve", lambda p: exp)  # "download" of the Hub id
    cfg = dict(tr.DEFAULTS, init_from="idiap/Optio-Qwen2-Audio-7B")
    tr.adopt_init(cfg)
    assert cfg["model_id"] == "idiap/Optio-Qwen2-Audio-7B" and cfg["backbone"] == "qwen2-audio"
    cfg = dict(tr.DEFAULTS, init_from=str(exp))  # a local folder stays a path
    tr.adopt_init(cfg)
    assert cfg["model_id"] == str(exp)
