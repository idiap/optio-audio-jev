# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch

from optio.api import (DecisionError, OptioModel, build_rows, decode_assets, default_info, format_answer,
                     limit_warnings, resolve_state, systemone)
from optio.readouts import JevHead

JEV_CFG = {"backbone": "qwen2-audio", "readout": "jev"}  # the Jev head with the Qwen-Audio-Jev prompt

Q = {
    "scene": {"type": "choice", "instructions": "Which scene?", "criteria": ["a cafe", "a park", "inside a bus"]},
    "dept": {"type": "choice", "instructions": "Which?", "criteria": {"billing": "refunds", "other": ""}},
    "quality": {"type": "score", "instructions": "Quality?", "criteria": ["bad", "fair", "good"], "range": [1, 5]},
    "laugh": {"type": "noul", "instructions": "Is someone laughing?"},
}


def test_build_rows():
    rows, meta = build_rows(Q)
    assert [r["primitive"] for r in rows] == ["choice", "choice", "score", "noul"]
    assert rows[1]["candidates"] == ["billing: refunds", "other"] and meta[1]["keys"] == ["billing", "other"]
    assert rows[2]["levels"] == 3 and rows[2]["criteria"] == "0 = bad, 1 = fair, 2 = good"
    assert [m["n"] for m in meta] == [3, 2, 3, 2]
    r2, m2 = build_rows({"q": {"type": "score", "instructions": "?",
                               "criteria": {"bad": "very annoying", "fair": "", "good": "not noticeable"}}})
    assert r2[0]["criteria"] == "0 = bad (very annoying), 1 = fair, 2 = good (not noticeable)"
    assert m2[0]["legend"] == ["bad", "fair", "good"] and m2[0]["n"] == 3


def test_format_answer():
    _, meta = build_rows(Q)
    a = format_answer(meta[0], [0.1, 0.7, 0.2] + [0.0] * 61)
    assert a["choice"] == "a park" and a["confidence"] == 0.55 and list(a["probabilities"]) == meta[0]["keys"]
    s = format_answer(meta[2], [0.0, 0.5, 0.5])
    assert s["score"] == 1.5 and s["value"] == 4.0 and s["legend"]["2"] == "good"
    assert s["confidence"] == 0.25  # 1 - E|level - 1| / uniform (0.5 / 0.667), as transformers computes it
    _, m2 = build_rows({"q": {"type": "score", "instructions": "?", "criteria": list("abcde")}})
    d = format_answer(m2[0], [0, 0, 0, 0, 1.0])
    assert d["range"] == [1, 5] and d["value"] == 5.0 and default_info(m2) == ["q: no score range given, using [1, 5] from the 5 criteria"]
    assert default_info(meta) == []  # explicit range: no notice
    n = format_answer(meta[3], 0.2)
    assert n["noul"] == 0.2 and n["confidence"] == 0.6


def test_trained_rows_and_warnings():
    h = JevHead(8)
    for lin in (h.choice, h.noul, h.score):
        torch.nn.init.zeros_(lin.weight); torch.nn.init.zeros_(lin.bias)
    with torch.no_grad():
        h.choice.weight[:13] = 1.0; h.score.bias[:5] = 0.1
    tr = h.trained_rows()
    assert tr == {"choice": 13, "score": 5}
    _, meta = build_rows({"c": {"type": "choice", "instructions": "?", "criteria": [str(i) for i in range(20)]},
                          "s": {"type": "score", "instructions": "?", "criteria": list("abcdefg")}})
    w = limit_warnings(meta, tr)
    assert len(w) == 2 and "20 options" in w[0] and "7 levels" in w[1]


class FakeBackbone(torch.nn.Module):
    d_model = 8

    def collate(self, exs):
        self.seen = exs
        return _Inputs(torch.randn(len(exs), self.d_model, generator=torch.Generator().manual_seed(0)))

    def forward(self, inputs):
        return inputs.h


class _Inputs:
    def __init__(self, h):
        self.h = h

    def to(self, dev):
        return self


def test_predict_end_to_end_cpu():
    torch.manual_seed(0)
    model = OptioModel(FakeBackbone(), JevHead(8), JEV_CFG, name="fake")
    res = model.predict({"audio": np.zeros(32000, np.float32), "sampling_rate": 32000}, Q)
    assert list(res["answers"]) == list(Q) and res["usage"] == {"input_tokens": 0, "output_tokens": 0} and res["info"] == []
    assert res["answers"]["scene"]["choice"] in ("a cafe", "a park", "inside a bus")
    p = res["answers"]["scene"]["probabilities"]
    assert abs(sum(p.values()) - 1) < 1e-3
    assert 0 <= res["answers"]["laugh"]["noul"] <= 1 and 1 <= res["answers"]["quality"]["value"] <= 5
    ex = model.bb.seen
    assert len(ex) == 4 and len(ex[0]["audio"]) == 1 and len(ex[0]["audio"][0]) == 16000  # resampled 32k -> 16k
    assert "(1) a park" in ex[0]["text"]


# ---- Jev System One compatibility ----
import base64  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402


def _wav_b64(n=16000, sr=16000):
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, np.zeros(n, np.float32), sr, format="WAV")
    return base64.b64encode(buf.getvalue()).decode()


def test_noul_criteria_true_false():
    rows, meta = build_rows({"s": {"type": "noul", "instructions": "Is the speaker sarcastic?",
                                   "criteria": {"true": "the speaker is sarcastic", "false": "sincere"}}})
    assert rows[0]["true_meaning"] == "the speaker is sarcastic"  # the trained slot
    assert any("criteria.false" in n for n in default_info(meta))  # accepted, not in the prompt
    rows, _ = build_rows({"s": {"type": "noul", "instructions": "?", "true_meaning": "old field"}})
    assert rows[0]["true_meaning"] == "old field"
    with pytest.raises(DecisionError):
        build_rows({"s": {"type": "noul", "instructions": "?", "criteria": {"maybe": "x"}}})


def test_single_option_and_errors():
    rows, meta = build_rows({"one": {"type": "choice", "instructions": "?", "criteria": {"only": None}},
                             "two": {"type": "choice", "instructions": "?", "criteria": {"a": None, "b": "bee"}}})
    assert len(rows) == 1 and meta[0]["row"] is None and meta[1]["row"] == 0
    a = format_answer(meta[0], None)
    assert a == {"type": "choice", "choice": "only", "probabilities": {"only": 1.0}, "confidence": 1.0}
    assert rows[0]["candidates"] == ["a", "b: bee"]
    rows, meta = build_rows({"many": {"type": "choice", "instructions": "?", "criteria": [str(i) for i in range(300)]}})
    assert meta[0]["n"] == 300  # no cap in the request schema (the option-token readout has none)
    for bad in ({}, {"q": {"type": "choice", "instructions": "?"}},
                {"q": {"type": "score", "instructions": "?", "criteria": ["x"]}},
                {"q": {"type": "box", "instructions": "?"}}, {"q": {"instructions": "?"}}):
        with pytest.raises(DecisionError):
            build_rows(bad)


def test_assets_and_state():
    assets = decode_assets({"clip-a": {"type": "audio", "format": "wav", "data_base64": _wav_b64(32000, 32000)},
                            "clip-b": {"type": "audio", "format": "wav", "data_base64": _wav_b64()}})
    clips, info = resolve_state("clip-a", {"clip-a": assets["clip-a"]})
    assert len(clips) == 1 and len(clips[0]) == 16000 and info == []  # 32 kHz resampled
    clips, _ = resolve_state(["clip-b", "clip-a"], assets)
    assert [len(c) for c in clips] == [16000, 16000]
    clips, info = resolve_state("compare clip-b with clip-a", assets)
    assert len(clips) == 2 and info  # keys in order of appearance; text noted as unused
    for bad in ("no reference", ["clip-a"]):  # no audio / clip-b unreferenced
        with pytest.raises(DecisionError):
            resolve_state(bad, assets)
    for a in ({"type": "image", "format": "png", "data_base64": "AA=="}, {"format": "wav", "data_base64": "@@"},
              {"format": "aiff", "data_base64": "AA=="}, {"format": "wav", "data_base64": "AAAA"}):
        with pytest.raises(DecisionError):
            decode_assets({"x": a})


def test_systemone_request_cpu():
    torch.manual_seed(0)
    model = OptioModel(FakeBackbone(), JevHead(8), JEV_CFG, name="fake")
    req = {"model": "fake", "state": "clip-1",
           "assets": {"clip-1": {"type": "audio", "format": "wav", "data_base64": _wav_b64()}},
           "questions": {"laugh": {"type": "noul", "instructions": "Is someone laughing?",
                                   "criteria": {"true": "someone laughs"}},
                         "one": {"type": "choice", "instructions": "?", "criteria": {"only": None}},
                         "scene": Q["scene"]}}
    status, res = systemone(model, json.loads(json.dumps(req)))
    assert status == 200 and list(res["answers"]) == ["laugh", "one", "scene"]
    assert set(res["usage"]) == {"input_tokens", "output_tokens"} and res["answers"]["one"]["confidence"] == 1.0
    assert "yes means: someone laughs" in model.bb.seen[0]["text"] or "true means: someone laughs" in model.bb.seen[0]["text"]
    assert systemone(model, {**req, "model": "other"})[0] == 404
    s, err = systemone(model, {**req, "state": "nothing"})
    assert s == 422 and err["error"]["code"] == "audio_required"
    s, err = systemone(model, {k: v for k, v in req.items() if k != "questions"})
    assert s == 422
    big = {"model": "fake", "state": "clip-1", "assets": req["assets"],
           "questions": {"c": {"type": "choice", "instructions": "?", "criteria": [str(i) for i in range(70)]}}}
    s, err = systemone(model, big)  # fixed-size Jev head: 64 slots
    assert s == 422 and err["error"]["code"] == "too_many_options"


def test_server_roundtrip_cpu():
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    from optio.server import make_handler
    import tempfile
    model = OptioModel(FakeBackbone(), JevHead(8), JEV_CFG, name="fake")
    pack = Path(tempfile.mkdtemp())
    (pack / "index.html").write_text("<p>pack</p>"); (pack / "01_a.wav").write_bytes(b"RIFF")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(model, ["fake"], pack, demo=True))
    api_only = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(model, ["fake"]))
    threading.Thread(target=api_only.serve_forever, daemon=True).start()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        page = urllib.request.urlopen(url + "/")
        assert page.status == 200 and b"/v1/systemone" in page.read()
        with pytest.raises(urllib.error.HTTPError) as e:  # no demo page unless --demo
            urllib.request.urlopen(f"http://127.0.0.1:{api_only.server_address[1]}/")
        assert e.value.code == 404
        assert urllib.request.urlopen(url + "/pack/").read() == b"<p>pack</p>"
        f = urllib.request.urlopen(url + "/pack/01_a.wav")
        assert f.read() == b"RIFF" and "attachment" in f.headers["Content-Disposition"]
        for bad in ("/pack/../server.py", "/pack/%2e%2e/x", "/pack/nope.wav"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(url + bad)
        models = json.load(urllib.request.urlopen(url + "/v1/models"))
        assert models["data"][0]["id"] == "fake" and models["data"][0]["generate"] is False
        req = urllib.request.Request(url + "/v1/generate", data=b"{}", headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 403 and json.load(e.value)["error"]["code"] == "generation_disabled"
        body = json.dumps({"model": "fake", "state": "c",
                           "assets": {"c": {"type": "audio", "format": "wav", "data_base64": _wav_b64()}},
                           "questions": {"q": Q["quality"]}}).encode()
        r = urllib.request.urlopen(urllib.request.Request(url + "/v1/systemone", body, {"Content-Type": "application/json"}))
        res = json.load(r)
        assert r.status == 200 and res["answers"]["q"]["type"] == "score"
        bad = urllib.request.Request(url + "/v1/systemone", b'{"model": "fake"}', {"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad)
        assert e.value.code == 422
    finally:
        srv.shutdown()
        api_only.shutdown()


def test_forward_chunks_and_oom_halving():
    import torch
    from optio.api import OptioModel

    class BB:
        def collate(self, exs):
            if len(exs) > self.limit:
                raise torch.cuda.OutOfMemoryError("fake")
            self.sizes.append(len(exs))
            return {"attention_mask": torch.ones(len(exs), 3)}

    class Inputs(dict):
        def to(self, dev):
            return self

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def readout(self, bb, inputs, n, prims):
            B = len(n)
            ids = torch.arange(B, dtype=torch.float)[:, None]
            return {"choice": ids.expand(B, 4) * torch.arange(4.0), "score": torch.zeros(B, 4), "noul": ids[:, 0]}

    bb = BB(); bb.sizes = []; bb.limit = 5
    bb_collate = bb.collate
    bb.collate = lambda exs: Inputs(bb_collate(exs))
    m = OptioModel.__new__(OptioModel)
    m.bb, m.head = bb, Head()
    exs = [{"n": 4, "prim": 0} for _ in range(12)]
    out, tokens = m._forward(exs)
    assert len(out) == 12 and tokens == 36
    assert m.chunk == 3 and bb.sizes == [3, 3, 3, 3]  # 12 rows: 12 -> 6 -> 3 (halves the failed part)
    bb.limit = 0
    try:
        m._forward(exs[:1])
        assert False, "a single row that does not fit must raise"
    except torch.cuda.OutOfMemoryError:
        pass


def test_audio_list_forms():
    from optio.api import _audio_list
    x = np.random.default_rng(0).standard_normal(32000).astype(np.float32)
    one = _audio_list({"array": x, "sampling_rate": 32000})
    assert len(one) == 1 and len(one[0]) == 16000
    assert np.allclose(_audio_list({"audio": x, "sampling_rate": 32000})[0], one[0])
    two = _audio_list([{"array": x, "sampling_rate": 32000}, x[:16000]])
    assert [len(c) for c in two] == [16000, 16000]
    assert [len(c) for c in _audio_list({"audio": [x, x], "sampling_rate": 32000})] == [16000, 16000]


def test_max_audio_seconds():
    assets = decode_assets({"a": {"type": "audio", "format": "wav", "data_base64": _wav_b64(16000 * 3)}})
    assert len(resolve_state("a", assets, max_seconds=3)[0][0]) == 48000  # exactly at the limit: accepted
    with pytest.raises(DecisionError) as e:
        resolve_state("a", assets, max_seconds=2)
    assert e.value.code == "audio_too_long" and "0:03" in str(e.value) and "0:02" in str(e.value)


def test_server_limits_cpu():
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    from optio.server import make_handler
    model = OptioModel(FakeBackbone(), JevHead(8), JEV_CFG, name="fake")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(model, ["fake"], max_audio_seconds=2, rate_limit=4,
                                                             max_pending=2, trust_proxy="yes"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"

    def ask(n_questions=1, seconds=1, ip="203.0.113.7"):
        body = json.dumps({"model": "fake", "state": "c",
                           "assets": {"c": {"type": "audio", "format": "wav", "data_base64": _wav_b64(16000 * seconds)}},
                           "questions": {f"q{i}": Q["laugh"] for i in range(n_questions)}}).encode()
        req = urllib.request.Request(url + "/v1/systemone", body, {"Content-Type": "application/json",
                                                                    "X-Forwarded-For": ip})
        try:
            r = urllib.request.urlopen(req)
            return r.status, json.load(r), r.headers
        except urllib.error.HTTPError as e:
            return e.code, json.load(e), e.headers

    try:
        assert json.load(urllib.request.urlopen(url + "/v1/models"))["data"][0]["max_audio_seconds"] == 2
        status, res, _ = ask(seconds=3)
        assert status == 422 and res["error"]["code"] == "audio_too_long"
        assert ask(5)[0] == 422  # more questions than the per-minute budget: can never pass
        assert ask(3)[0] == 200  # 1 (rejected for its audio, still counted) + 3 = 4 questions
        status, res, headers = ask()
        assert status == 429 and res["error"]["code"] == "rate_limited" and int(headers["Retry-After"]) >= 1
        assert ask(ip="198.51.100.9")[0] == 200  # another client has its own budget
    finally:
        srv.shutdown()


def test_prompt_too_long():
    class Mask(dict):
        def to(self, dev):
            return self

    class LongBackbone(FakeBackbone):
        max_tokens = 10

        def collate(self, exs):  # prompt length grows with the number of options
            n = [len(e["text"].split(")")) for e in exs]
            L = max(n)
            return Mask(attention_mask=torch.tensor([[0] * (L - k) + [1] * k for k in n]))

    model = OptioModel(LongBackbone(), JevHead(8), JEV_CFG, name="fake")
    many = {"type": "choice", "instructions": "Which?", "criteria": [f"option {i}" for i in range(12)]}
    with pytest.raises(DecisionError) as e:
        model.predict(np.zeros(16000, np.float32), {"ok": Q["laugh"], "big": many})
    assert e.value.code == "prompt_too_long" and str(e.value).startswith("big:")


def test_check_length():
    from optio.backbone import PromptTooLong, check_length
    m = torch.tensor([[0, 1, 1], [1, 1, 1]])
    check_length(m, 3)
    check_length(m, None)
    with pytest.raises(PromptTooLong) as e:
        check_length(m, 2)
    assert e.value.index == 1 and e.value.tokens == 3


def test_max_questions():
    model = OptioModel(FakeBackbone(), JevHead(8), JEV_CFG, name="fake")
    req = {"model": "fake", "state": "c", "questions": {"a": Q["laugh"], "b": Q["laugh"]},
           "assets": {"c": {"type": "audio", "format": "wav", "data_base64": _wav_b64()}}}
    status, body = systemone(model, req, max_questions=1)
    assert status == 422 and "at most 1 questions" in body["error"]["message"]


def test_quantization_config(monkeypatch):
    import torch
    from optio.backbone import quantization_config
    assert quantization_config(None, ("lm_head",)) is None
    with pytest.raises(ValueError):
        quantization_config("int4", ("lm_head",))
    monkeypatch.setattr(torch, "__version__", "2.6.0+cu124")
    with pytest.raises(RuntimeError, match="PyTorch 2.9"):
        quantization_config("fp8", ("lm_head",))
    monkeypatch.setattr(torch, "__version__", "2.9.1+cu126")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg = quantization_config("fp8", ("lm_head",))
    assert cfg.modules_to_not_convert == ["lm_head"]
