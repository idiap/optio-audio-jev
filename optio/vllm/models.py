# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""vLLM model classes for the Optio models: vLLM's backbone as a pooling model whose pooler applies the Optio readout.

Each request returns its option logits z_1..z_n, one per [OPT] token, in prompt order (pooling task
"token_classify"). Equivalent to optio.readouts.OptioHead:
  - the [OPT] embedding (opt_embed of readout.safetensors) is written into the [OPT] row of the embedding table as
    the weights stream in (OptioHead swaps it in with a forward hook; same values, bf16);
  - q = final hidden state at the last prompt token, O = final hidden states at the [OPT] tokens, standardised with
    the stored mu / sigma; rank 0: z_k = q'.o_k' * exp(s) / sqrt(d); rank r: z_k = (A q').(B o_k') / sqrt(r); fp32;
  - a model published as an adapter (Optio-Qwen3-Omni-30B-A3B) is merged into the base weights as they stream in
    (LoRA deltas B A * alpha / r and the audio-adaptor weights); no merged copy is written to disk. vLLM's own LoRA
    support is not used: it does not cover the audio encoder.
The Optio export is found through hf_overrides["optio_path"] (set by optio.vllm.engine_args), else $OPTIO_PATH,
else the model path. Tested with vLLM 0.34.
"""
import json
import math
import os

import torch
from safetensors.torch import load_file
from vllm.model_executor.layers.pooler import Pooler, PoolingParamsUpdate
from vllm.model_executor.layers.pooler.tokwise.methods import AllPool
from vllm.model_executor.models.adapters import _create_pooling_model_cls
from vllm.model_executor.models.qwen2_audio import Qwen2AudioForConditionalGeneration
from vllm.model_executor.models.qwen3_omni_moe_thinker import Qwen3OmniMoeThinkerForConditionalGeneration

OPT_TOKEN = "[OPT]"


def _file(path, name):
    if os.path.isdir(path):
        return os.path.join(path, name)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(path, name)


def _optio_path(model_config):
    return getattr(model_config.hf_config, "optio_path", None) or os.environ.get("OPTIO_PATH") or model_config.model


class OptioPooler(Pooler):
    def __init__(self, optio_path, opt_id):
        super().__init__()
        self.opt_id = opt_id
        self.all = AllPool()  # every computed prompt token's hidden state (also across chunked prefill)
        sd = load_file(_file(optio_path, "readout.safetensors"))
        self.rank = sd["A.0.weight"].shape[0] if "A.0.weight" in sd else 0
        keys = ["mu_q", "sigma_q", "mu_o", "sigma_o", "opt_embed"] + (["A.0.weight", "B.0.weight"] if self.rank
                                                                      else ["log_scale"])
        for k in keys:
            self.register_buffer(k.replace(".0.weight", ""), sd[k].float(), persistent=False)

    def get_supported_tasks(self):
        return {"token_classify"}

    def get_pooling_updates(self, task):
        return PoolingParamsUpdate(requires_token_ids=True)

    def forward(self, hidden_states, pooling_metadata):
        out = []
        for h, t in zip(self.all(hidden_states, pooling_metadata), pooling_metadata.get_prompt_token_ids_cpu()):
            if h is None:  # prompt not finished yet (chunked prefill)
                out.append(None)
                continue
            dev = h.device
            # h holds the states of the computed tokens only: after a prefix-cache hit (opt-in,
            # PoolingParams(skip_reading_prefix_cache=False)) the cached leading tokens have none
            offset = len(t) - h.shape[0]
            pos = torch.nonzero(t == self.opt_id, as_tuple=True)[0] - offset
            if len(pos) and int(pos.min()) < 0:
                raise ValueError("an [OPT] token fell inside the reused prefix cache; "
                                 "send this request with skip_reading_prefix_cache=True")
            pos = pos.to(dev)
            q = (h[-1].float() - self.mu_q.to(dev)) / self.sigma_q.to(dev)
            O = (h[pos].float() - self.mu_o.to(dev)) / self.sigma_o.to(dev)
            if self.rank == 0:
                z = O @ q * self.log_scale.to(dev).exp() / math.sqrt(q.shape[0])
            else:
                z = (O @ self.B.to(dev).T) @ (self.A.to(dev) @ q) / math.sqrt(self.rank)
            out.append(z)
        return out


def _opt_id(tokenizer_path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    opt_id = tok.convert_tokens_to_ids(OPT_TOKEN)
    if opt_id is None or opt_id == tok.unk_token_id:
        raise ValueError(f"{tokenizer_path}: the tokenizer has no {OPT_TOKEN} token (see optio.vllm.engine_args)")
    return opt_id


class _OptioMixin:
    """Pooler from the Optio export; [OPT] embedding (and, for adapters, the adapter weights) applied while loading."""

    def _init_pooler(self, vllm_config, prefix=""):
        mc = vllm_config.model_config
        return OptioPooler(_optio_path(mc), _opt_id(mc.tokenizer))

    def _patch_weights(self, weights):
        return weights

    def load_weights(self, weights):
        opt_id, opt = self.pooler.opt_id, self.pooler.opt_embed

        def stream():
            for name, w in self._patch_weights(weights):
                if name.endswith("model.embed_tokens.weight") and not name.startswith(("talker.", "code2wav.")):
                    w = w.clone()
                    w[opt_id] = opt.to(w.dtype)
                    self._opt_written = True
                yield name, w

        loaded = super().load_weights(stream())
        if not getattr(self, "_opt_written", False):
            raise RuntimeError("no embedding table seen while loading: the [OPT] embedding was not written")
        return loaded


class OptioQwen2Audio(_OptioMixin, _create_pooling_model_cls(Qwen2AudioForConditionalGeneration)):
    pass


class OptioQwen3Omni(_OptioMixin, _create_pooling_model_cls(Qwen3OmniMoeThinkerForConditionalGeneration)):
    def _init_pooler(self, vllm_config, prefix=""):
        self._optio_path = _optio_path(vllm_config.model_config)
        return super()._init_pooler(vllm_config, prefix)

    def _patch_weights(self, weights):
        path = self._optio_path
        lcfg = json.load(open(_file(path, "readout_config.json")))["lora"]
        scale = lcfg["alpha"] / lcfg["r"]
        ad = load_file(_file(path, "adapter.safetensors"))

        def base_name(k):  # adapter names (transformers thinker) -> base checkpoint names
            return k.replace("model.model.language_model.", "thinker.model.").replace(
                "model.model.audio_tower.", "thinker.audio_tower.")
        lora, replace = {}, {}
        for k, v in ad.items():
            if ".lora_A." in k:
                lora[base_name(k.replace(".lora_A.default.weight", ".weight"))] = (
                    v.float(), ad[k.replace("lora_A", "lora_B")].float())
            elif ".lora_B." not in k:
                replace[base_name(k)] = v
        done = set()
        for name, w in weights:
            if name in replace:
                w = replace[name].to(w.dtype)
                done.add(name)
            elif name in lora:
                A, B = lora[name]
                w = (w.float() + scale * (B.to(w.device) @ A.to(w.device))).to(w.dtype)
                done.add(name)
            yield name, w
        missing = (set(lora) | set(replace)) - done
        if missing:
            raise RuntimeError(f"adapter weights not applied: {sorted(missing)[:5]} ...")
