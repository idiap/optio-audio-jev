# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""vLLM support for the Optio models (pip install "optio-audio-jev[vllm]").

    from optio.vllm import OptioVLLM
    model = OptioVLLM.from_pretrained("idiap/Optio-Qwen2-Audio-7B")
    model.predict("clip.wav", {...})            # same questions and answers as optio.OptioModel.predict

vLLM runs its own implementation of the backbone (Qwen2-Audio, or the Qwen3-Omni thinker) as a pooling model whose
pooler applies the Optio readout (optio.vllm.models); each request returns its option logits, one per [OPT] token.
The package registers the two model classes with vLLM through the vllm.general_plugins entry point, so vLLM's
engine and worker processes find them too. engine_args() gives the arguments that point vLLM at an Optio model.
optio-serve serves it with the System One API (vLLM is its default backend when installed); `python -m optio.vllm
MODEL` prints the command for vLLM's own server (`vllm serve`, raw option logits at POST /pooling).

Only exported Optio models (the Hub releases, or folders written by optio-export) are supported; training runs and
the Jev head baseline are served with transformers (optio.OptioModel).
"""
import os
from pathlib import Path

ARCHITECTURES = {"qwen2-audio": "OptioQwen2AudioForDecision", "qwen3-omni": "OptioQwen3OmniForDecision"}
MAX_AUDIO_S = {"qwen2-audio": 30.0}  # Qwen2-Audio reads the first 30 s of a clip (as its processor does in optio)
MAX_CLIPS = 2  # audio clips per question (two for speaker verification)
# longest prompt in tokens: Qwen2-Audio reads at most 30 s; Qwen3-Omni about 40 min of audio (~13 tokens/s), within its
# 65,536 positions; on one H100 80 GB the KV cache still holds ~100k tokens
MAX_MODEL_LEN = {"qwen2-audio": 8192, "qwen3-omni": 32768}
HOP = 160  # audio samples per feature frame (Whisper feature extractor at 16 kHz)


def register():
    """vllm.general_plugins entry point: the model classes are imported only when vLLM needs them."""
    from vllm import ModelRegistry
    ModelRegistry.register_model(ARCHITECTURES["qwen2-audio"], "optio.vllm.models:OptioQwen2Audio")
    ModelRegistry.register_model(ARCHITECTURES["qwen3-omni"], "optio.vllm.models:OptioQwen3Omni")


def opt_tokenizer(base_model):
    """A copy of the base model's tokenizer with [OPT] added (ids as in optio: the first free id), for models
    published as an adapter on a public base (Optio-Qwen3-Omni-30B-A3B). Written once under
    $OPTIO_CACHE (default ~/.cache/optio)."""
    out = Path(os.environ.get("OPTIO_CACHE", Path.home() / ".cache" / "optio")) / "tokenizers" / base_model.replace("/", "--")
    if not (out / "tokenizer_config.json").exists():
        from transformers import AutoTokenizer

        from ..readouts import add_opt_token
        tok = AutoTokenizer.from_pretrained(base_model)
        add_opt_token(tok)
        tmp = out.with_name(out.name + f".tmp{os.getpid()}")  # written aside, then renamed: safe for parallel starts
        tok.save_pretrained(tmp)
        if out.exists():
            import shutil
            shutil.rmtree(tmp)
        else:
            tmp.replace(out)
    return str(out)


def installed():
    """True if vLLM can be imported (pip install "optio-audio-jev[vllm]"); vLLM itself is not imported."""
    import importlib.util
    return importlib.util.find_spec("vllm") is not None


def _checked(path_or_repo, revision=None):
    """(local path, optio config) of a model that runs on vLLM; ValueError saying why otherwise."""
    from ..model import is_export, load_config, readout_name, resolve
    path = resolve(path_or_repo, revision)
    if not is_export(path):
        raise ValueError(f"{path_or_repo}: vLLM needs an exported model (a Hub id or a folder written by optio-export)")
    cfg = load_config(path)
    if readout_name(cfg) != "optio":
        raise ValueError(f"{path_or_repo}: only the Optio readout runs on vLLM; serve the Jev head with transformers")
    if cfg["backbone"] not in ARCHITECTURES:
        raise ValueError(f"{path_or_repo}: no vLLM model class for backbone {cfg['backbone']!r}")
    return path, cfg


def unsupported(path_or_repo, revision=None):
    """None if the model runs on vLLM, else the reason it does not (used by optio-serve --backend auto)."""
    try:
        _checked(path_or_repo, revision)
    except ValueError as e:
        return str(e)
    return None


def engine_args(path_or_repo, revision=None):
    """(optio config, keyword arguments for vllm.LLM / vllm serve) for an exported Optio model."""
    from ..model import resolve
    path, cfg = _checked(path_or_repo, revision)
    if cfg["weights"] == "full":  # the export is a complete checkpoint, tokenizer with [OPT] included
        model = tokenizer = str(path)
    else:  # an adapter on the public base model: vLLM loads the base and merges the adapter while loading
        model = str(resolve(cfg["base_model"]))
        tokenizer = opt_tokenizer(cfg["base_model"])
    mm = {"audio": MAX_CLIPS} if cfg["backbone"] == "qwen2-audio" else {"audio": MAX_CLIPS, "image": 0, "video": 0}
    return cfg, {"model": model, "tokenizer": tokenizer, "runner": "pooling", "dtype": "bfloat16",
                 "hf_overrides": {"architectures": [ARCHITECTURES[cfg["backbone"]]], "optio_path": str(path)},
                 "limit_mm_per_prompt": mm, "max_model_len": MAX_MODEL_LEN[cfg["backbone"]]}


def __getattr__(name):  # lazy: importing optio.vllm does not import vLLM
    if name == "OptioVLLM":
        from .engine import OptioVLLM
        return OptioVLLM
    raise AttributeError(f"module optio.vllm has no attribute {name!r}")
