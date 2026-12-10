# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Building, loading and exporting models.

Two on-disk forms are supported everywhere (training warm starts, evaluation, the API and the server):

  a training run   <run>/config.json + <run>/best_weights.pt (written by optio-train)
  an export        readout_config.json + readout.safetensors, plus either
                   - a full Hugging Face checkpoint of the backbone in the same folder (weights "full": models
                     trained with full fine-tuning, e.g. Optio-Qwen2-Audio-7B), or
                   - adapter.safetensors with the LoRA and audio-adaptor weights, applied on top of the public base
                     model (weights "lora": e.g. Optio-Qwen3-Omni-30B-A3B)
                   written by optio-export; this is the form published on the Hugging Face Hub.
A Hub repository id (e.g. idiap/Optio-Qwen2-Audio-7B) is downloaded first.
Temperatures fitted by optio-calibrate (one per decision type) are part of the config: <run>/temperature.json,
or "temperature" in readout_config.json; every loader applies them.
"""
import json
from pathlib import Path

import torch

from .backbone import BACKBONES
from .readouts import JevHead, OptioHead

EXPORT_FORMAT = 1
READOUT_ALIASES = {"opt": "optio", "optio": "optio", "jev": "jev"}


# ------------------------------------------------------------------------------------------------ config helpers
def readout_name(cfg):
    return READOUT_ALIASES[cfg.get("readout", "jev")]


def prompt_cfg(cfg):
    """Prompt style and layout of a run / export config (optio.prompts.serialize keyword arguments)."""
    if readout_name(cfg) == "optio":
        return {"style": "optio", "layout": cfg.get("opt_layout", "inline")}
    return {"style": "jev", "layout": "inline"}


def optio_rank(cfg):
    """Width of Optio's optional maps for a run / export config; 0 = no maps (also research configs with
    opt_map: none)."""
    return 0 if cfg.get("opt_map") == "none" else int(cfg.get("opt_rank", 0))


def make_head(cfg, bb, device):
    """A freshly initialized readout for a config, attached to the backbone."""
    if readout_name(cfg) == "optio":
        head = OptioHead(bb.d_model, optio_rank(cfg), cfg.get("opt_init", "tied"),
                         cfg.get("opt_init_scale", 0.1))
    else:
        head = JevHead(bb.d_model)
    return head.to(device).attach(bb)


def setup_trainable(cfg, bb, head, verbose=True):
    """Freeze everything, then unfreeze (mode "full") or inject LoRA into (mode "lora") the backbone. The
    embedding table and LM head always stay frozen; the audio adaptor trains unless train_adaptor is false."""
    model = bb.model
    for p in model.parameters():
        p.requires_grad_(False)
    mode = cfg.get("mode", "lora")
    if mode == "lora":
        from peft import LoraConfig, inject_adapter_in_model
        lcfg = LoraConfig(r=cfg.get("lora_r", 16), lora_alpha=cfg.get("lora_alpha", 32),
                          lora_dropout=cfg.get("lora_dropout", 0.05),
                          target_modules=bb.lora_targets(cfg.get("train_encoder", False)))
        inject_adapter_in_model(lcfg, model)
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.data = p.data.float()
                p.requires_grad_(True)
    elif mode == "full":
        for n, p in model.named_parameters():
            if "lm_head" in n or "embed_tokens" in n:
                continue
            if ("audio_tower" in n and not cfg.get("train_encoder", False)) or ".visual." in n:
                continue
            p.requires_grad_(True)
    elif mode != "head":
        raise ValueError(f"mode must be head, lora or full, got {mode!r}")
    if mode in ("lora", "full") and cfg.get("train_adaptor", True):
        for m in bb.adaptor_modules():
            for p in m.parameters():
                p.data = p.data.float() if mode == "lora" else p.data
                p.requires_grad_(True)
    if cfg.get("grad_ckpt", False) and mode != "head":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        try:
            model.enable_input_require_grads()
        except Exception:  # noqa: BLE001 (not every model needs it)
            pass
    if verbose:
        n_bb = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_head = sum(p.numel() for p in head.parameters())
        print(f"trainable: backbone {n_bb / 1e6:.2f}M, readout {n_head / 1e3:.1f}k", flush=True)


def trainable_state(bb, head):
    return {"head": head.state_dict(),
            "backbone": {n: p.detach().cpu() for n, p in bb.named_parameters() if p.requires_grad}}


def load_trainable_state(bb, head, sd):
    head.load_state_dict(sd["head"])
    res = bb.load_state_dict(sd.get("backbone", {}), strict=False)
    assert not res.unexpected_keys, f"unexpected keys in checkpoint: {res.unexpected_keys[:5]}"


# ------------------------------------------------------------------------------------------------ loading
def resolve(path_or_repo, revision=None):
    """A local folder, or a Hugging Face Hub model id (downloaded, then cached)."""
    p = Path(path_or_repo).expanduser()
    if p.exists():
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(str(path_or_repo), revision=revision))


def is_export(path):
    return (Path(path) / "readout_config.json").exists()


def load_config(path):
    """The config of a run or an export, in run-config form (keys of optio.train.DEFAULTS)."""
    path = Path(path)
    if is_export(path):
        rc = json.loads((path / "readout_config.json").read_text())
        assert rc.get("format", 1) <= EXPORT_FORMAT, "export written by a newer optio version"
        cfg = {"backbone": rc["backbone"], "readout": rc["readout"], "name": rc.get("name"),
               "base_model": rc["base_model"], "weights": rc["weights"], "train_adaptor": rc.get("train_adaptor", True),
               "opt_rank": rc.get("optio", {}).get("rank", 512), "opt_layout": rc.get("optio", {}).get("layout", "inline")}
        if rc["weights"] == "full":
            cfg.update(model_id=str(path), mode="full")
        else:
            cfg.update(model_id=rc["base_model"], mode="lora", **{f"lora_{k}": v for k, v in rc["lora"].items()
                                                                  if k in ("r", "alpha", "dropout")},
                       train_encoder=rc["lora"].get("train_encoder", False))
        if rc.get("temperature"):
            cfg["temperature"] = rc["temperature"]
        return cfg
    cfg = json.loads((path / "config.json").read_text())
    if (path / "temperature.json").exists():  # optio-calibrate on a training run
        cfg["temperature"] = json.loads((path / "temperature.json").read_text())
    return cfg


def load_weights(path, weights="best_weights.pt"):
    """The trainable state of a run or an export ({"head": ..., "backbone": ...}), on the CPU."""
    path = Path(path)
    if is_export(path):
        from safetensors.torch import load_file
        sd = {"head": load_file(str(path / "readout.safetensors")), "backbone": {}}
        if (path / "adapter.safetensors").exists():
            sd["backbone"] = load_file(str(path / "adapter.safetensors"))
        return sd
    return torch.load(path / weights, map_location="cpu", weights_only=True)


def load_model(path_or_repo, device="cuda", weights="best_weights.pt", revision=None, quantize=None):
    """(backbone, readout, config) in eval mode, ready for inference. quantize="fp8": FP8 weights for the language
    model (optio.backbone.quantization_config); for released models and export folders, and LoRA training runs."""
    # cuDNN attention (PyTorch's default on recent GPUs since 2.9, which quantize="fp8" needs) builds a plan for every
    # new sequence length, per thread: a first answer on a new clip then took several times longer. Flash and
    # memory-efficient attention need no plan.
    torch.backends.cuda.enable_cudnn_sdp(False)
    path = resolve(path_or_repo, revision)
    cfg = load_config(path)
    cfg["grad_ckpt"] = False
    if quantize and cfg.get("mode") == "full" and not is_export(path):
        raise ValueError("quantize: a full fine-tuning run keeps its backbone in best_weights.pt; export it first "
                         "(optio-export RUN OUT) and quantize the export")
    kw = {"quantize": quantize} if quantize else {}
    bb = BACKBONES[cfg["backbone"]](cfg["model_id"], **kw).to(device)
    head = make_head(cfg, bb, device)
    setup_trainable(cfg, bb, head, verbose=False)  # recreates the LoRA modules, so that their weights load
    load_trainable_state(bb, head, load_weights(path, weights))
    for p in list(bb.parameters()) + list(head.parameters()):
        p.requires_grad_(False)
    bb.eval()
    head.eval()
    return bb, head, cfg


# ------------------------------------------------------------------------------------------------ export
def public_name(cfg):
    """Optio-<base> for the Optio readout, <base>-Jev for the Jev head (base = the base checkpoint's name without
    organization and "-Instruct"), e.g. Optio-Qwen3-Omni-30B-A3B."""
    if cfg.get("name"):
        return cfg["name"]
    base = (cfg.get("base_model") or cfg.get("model_id") or "").split("/")[-1].removesuffix("-Instruct")
    return f"Optio-{base}" if readout_name(cfg) == "optio" else f"{base}-Jev"


def export(run, out, name=None, weights="best_weights.pt", max_shard_size="5GB"):
    """Write a training run in the published form (see the module docstring). Needs CPU memory for the backbone
    when the run is a full fine-tuning run (about 17 GB for Qwen2-Audio-7B); no GPU."""
    from safetensors.torch import save_file

    run, out = Path(run), Path(out)
    cfg = json.loads((run / "config.json").read_text())
    sd = torch.load(run / weights, map_location="cpu", weights_only=True, mmap=True)
    out.mkdir(parents=True, exist_ok=True)
    base = cfg.get("model_id") or BACKBONES[cfg["backbone"]].default_model_id
    rc = {"format": EXPORT_FORMAT, "name": name or public_name(dict(cfg, base_model=base)),
          "readout": readout_name(cfg), "backbone": cfg["backbone"], "base_model": base,
          "train_adaptor": cfg.get("train_adaptor", True)}
    if rc["readout"] == "optio":
        rc["optio"] = {"rank": optio_rank(cfg), "layout": cfg.get("opt_layout", "inline")}
    if (run / "temperature.json").exists():  # optio-calibrate
        rc["temperature"] = json.loads((run / "temperature.json").read_text())
    if cfg["mode"] == "full":
        rc["weights"] = "full"
        _export_full(cfg, base, sd["backbone"], out, max_shard_size)
    elif cfg["mode"] == "lora":
        rc["weights"] = "lora"
        rc["lora"] = {"r": cfg.get("lora_r", 16), "alpha": cfg.get("lora_alpha", 32),
                      "dropout": cfg.get("lora_dropout", 0.05), "train_encoder": cfg.get("train_encoder", False)}
        save_file({k: v.contiguous() for k, v in sd["backbone"].items()}, str(out / "adapter.safetensors"))
    else:
        raise ValueError("head-only runs: export the readout and use the public base model")
    save_file({k: v.contiguous() for k, v in sd["head"].items()}, str(out / "readout.safetensors"))
    (out / "readout_config.json").write_text(json.dumps(rc, indent=1) + "\n")
    from .hf import write_hf_files
    write_hf_files(out)  # transformers pipeline("decision", ..., trust_remote_code=True)
    print(f"exported {run} -> {out} ({rc['name']}, weights {rc['weights']})", flush=True)
    return rc


def _export_full(cfg, base, bb_sd, out, max_shard_size):
    """Base model with the fine-tuned weights, saved as a standard Hugging Face checkpoint (LM head and embedding
    table are the base model's: they are never trained)."""
    from transformers import AutoProcessor

    from .readouts import add_opt_token
    cls = {"qwen2-audio": "Qwen2AudioForConditionalGeneration"}.get(cfg["backbone"])
    if cls is None:
        raise ValueError(f"full export is implemented for qwen2-audio, not {cfg['backbone']}")
    import transformers
    model = getattr(transformers, cls).from_pretrained(base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    # run parameter names are those of the backbone wrapper (optio.backbone): "model.<HF parameter name>"
    names = dict(model.named_parameters())
    sd = {}
    for k, v in bb_sd.items():
        assert k.startswith("model."), k
        hk = k[len("model."):]
        assert hk in names, f"{k}: no such parameter in {cls}"
        assert names[hk].shape == v.shape, (k, names[hk].shape, v.shape)
        sd[hk] = v.to(names[hk].dtype)
    res = model.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys, res.unexpected_keys[:5]
    print(f"replaced {len(sd)} of {len(names)} tensors of {base}; untouched: "
          f"{sorted({n.split('.')[0] + '.' + n.split('.')[1] for n in names if n not in sd})}", flush=True)
    model.save_pretrained(out, max_shard_size=max_shard_size)
    proc = AutoProcessor.from_pretrained(base)
    add_opt_token(proc.tokenizer)
    proc.save_pretrained(out)
