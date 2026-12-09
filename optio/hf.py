# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Hugging Face `pipeline("decision")` support.

The published repositories declare their own `decision` pipeline (remote code, `optio_decision.py`, which only
imports this module), so the transformers call works unchanged:

    from transformers import pipeline
    decide = pipeline("decision", model="idiap/Optio-Qwen2-Audio-7B", trust_remote_code=True)
    decide({"state": "clip.wav", "questions": {"speech": {"type": "noul", "instructions": "Is there speech?"}}})
    # -> {"speech": {"type": "noul", "noul": 0.97, "confidence": 0.94}}

Requests and answers are those of transformers' DecisionPipeline (System One: `state`, `questions`, optional
`assets`; answers keyed by question name). Audio is given like the pipeline's images: as `assets` referenced from
the state by key, each a System One asset ({"type": "audio", "format": "wav", "data_base64": ...}), a path, a URL,
an array at 16 kHz or {"array", "sampling_rate"}; or, without assets, directly as the state (one clip or a list).
"""
import io
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import Pipeline, PreTrainedConfig

from .api import SR, DecisionError, OptioModel, _resample, decode_assets, resolve_state

log = logging.getLogger("optio")

MODULE = "optio_decision"  # the remote-code file in each repository
REMOTE_CODE = '''\
# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-License-Identifier: Apache-2.0
"""transformers entry points of this model: pipeline("decision", model=<this repo>, trust_remote_code=True).
The code is in the optio package (https://github.com/idiap/optio-audio-jev, optio/hf.py)."""
try:
    from optio.hf import OptioConfig, OptioDecisionPipeline, OptioForDecision  # noqa: F401
except ImportError as e:
    raise ImportError("This model needs the optio package: "
                      "pip install git+https://github.com/idiap/optio-audio-jev") from e
'''
HF_FIELDS = {  # added to config.json: the remote-code classes and the custom `decision` pipeline
    "auto_map": {"AutoConfig": f"{MODULE}.OptioConfig", "AutoModel": f"{MODULE}.OptioForDecision"},
    "custom_pipelines": {"decision": {"impl": f"{MODULE}.OptioDecisionPipeline", "pt": ["AutoModel"]}},
}


class OptioConfig(PreTrainedConfig):
    """config.json of repositories without a full checkpoint (LoRA exports): only names the model and its code."""
    model_type = "optio"


def write_hf_files(out):
    """Add the pipeline() entry points to an export folder: optio_decision.py, and config.json (the full
    checkpoint's config gets the remote-code fields; LoRA exports get a small OptioConfig)."""
    out = Path(out)
    (out / f"{MODULE}.py").write_text(REMOTE_CODE)
    f = out / "config.json"
    if f.exists():
        cfg = json.loads(f.read_text())
        auto = dict(HF_FIELDS["auto_map"])
        auto.pop("AutoConfig")  # keep the checkpoint's own config class (e.g. Qwen2AudioConfig)
        cfg.update(auto_map=auto, custom_pipelines=HF_FIELDS["custom_pipelines"])
    else:
        rc = json.loads((out / "readout_config.json").read_text())
        cfg = {"model_type": OptioConfig.model_type, "architectures": ["OptioForDecision"],
               "base_model": rc["base_model"], **HF_FIELDS}
    f.write_text(json.dumps(cfg, indent=2) + "\n")


class OptioForDecision(nn.Module):
    """The decision model behind the pipeline (loaded by AutoModel through the repository's remote code)."""

    def __init__(self, model: OptioModel, config=None, name_or_path=None):
        super().__init__()
        self.optio, self.config, self.name_or_path = model, config, name_or_path
        self.backbone, self.readout = model.bb, model.head  # registered, so that .to() moves them
        self.input_modalities, self.output_modalities = ("audio", "text"), ()

    @classmethod
    def register_for_auto_class(cls, auto_class="AutoModel"):
        pass

    @classmethod
    def from_pretrained(cls, path_or_repo, *args, config=None, device_map=None, revision=None, **kwargs):
        if isinstance(device_map, (str, torch.device)) and str(device_map) != "auto":
            device = str(device_map)
        elif isinstance(device_map, dict) and len(set(device_map.values())) == 1:
            device = str(next(iter(device_map.values())))
            device = f"cuda:{device}" if device.isdigit() else device
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return cls(OptioModel.from_pretrained(path_or_repo, device=device, revision=revision), config,
                   str(path_or_repo))

    @property
    def device(self):
        return next(self.readout.parameters()).device

    @property
    def dtype(self):
        return next(self.backbone.parameters()).dtype

    def can_generate(self):
        return False

    def forward(self, request):
        return self.decide(request)

    def decide(self, request):
        """One System One request (dict or JSON) -> answers keyed by question name."""
        return decide(self.optio, request)


def _load(x):
    """One clip given as an asset value -> (float32 samples, sampling rate)."""
    if isinstance(x, dict):
        if "data_base64" in x:
            return decode_assets({"clip": x})["clip"]
        if "array" in x:
            return np.asarray(x["array"], dtype=np.float32), int(x.get("sampling_rate", SR))
        raise DecisionError("an audio dict needs data_base64 (System One asset) or array (+ sampling_rate)",
                            "invalid_asset")
    if isinstance(x, (str, Path)):
        import soundfile as sf
        s = str(x)
        if s.startswith(("http://", "https://")):
            from urllib.request import urlopen
            with urlopen(s, timeout=60) as r:  # noqa: S310 (the caller's own URL, as in the pipelines' images)
                s = io.BytesIO(r.read())
        y, sr = sf.read(s, dtype="float32", always_2d=True)
        return y.mean(1), sr
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().numpy()
    y = np.asarray(x, dtype=np.float32)
    return (y.mean(-1) if y.ndim == 2 else y), SR


def request_clips(state, assets=None):
    """The clips of a request: the assets the state references (System One), or the state itself."""
    if assets:
        return resolve_state(state, {k: _load(v) for k, v in assets.items()})
    items = state if isinstance(state, (list, tuple)) else [state]
    if not items:
        raise DecisionError("state has no audio", "audio_required")
    return [_resample(*_load(x)) for x in items], []


def decide(model: OptioModel, request):
    """System One request -> answers keyed by question name, as transformers' DecisionPipeline returns them."""
    if isinstance(request, str):
        request = json.loads(request)
    if not isinstance(request, dict) or "state" not in request or "questions" not in request:
        raise DecisionError('a request is {"state": ..., "questions": {...}, "assets"?: {...}}', "invalid_request")
    clips, info = request_clips(request["state"], request.get("assets"))
    res = model.predict(clips, request["questions"])
    for m in info + res["info"] + res["warnings"]:
        log.info(m)
    return res["answers"]


class OptioDecisionPipeline(Pipeline):
    """`pipeline("decision", model=<Optio repo>, trust_remote_code=True)`: the requests and answers of
    transformers' DecisionPipeline, with audio (see the module docstring)."""

    _load_tokenizer = False
    _load_processor = False
    _load_image_processor = False
    _load_feature_extractor = False
    _load_video_processor = False

    def _sanitize_parameters(self, **kwargs):
        return {}, {}, {}

    def preprocess(self, request):
        return {"request": request}

    def _forward(self, model_inputs):
        return {"answers": self.model.decide(model_inputs["request"])}

    def postprocess(self, model_outputs):
        return model_outputs["answers"]
