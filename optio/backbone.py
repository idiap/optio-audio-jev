# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Audio LLM backbones: audio clip(s) + a serialized question -> final-layer hidden states.

Each wrapper builds the chat prompt (system prompt, audio, question) and returns the final-norm hidden states.
No answer token is ever appended: the decision is read at the last prompt token, the position where the first
answer token would be generated. The vocabulary projection (LM head) is detached from the forward pass, since
decisions never need it, and kept aside so that free-text generation stays available (optio.api.generate_batch).

OPTIO_DEVICE_MAP (e.g. "balanced") splits a model's layers over all visible GPUs (naive model parallelism, for
GPUs smaller than the model's footprint). Unset: the model goes on one GPU.

quantize="fp8" (inference only) stores the language model's large weights in FP8 (transformers'
FineGrainedFP8Config, 128 x 128 blocks, quantized while loading): the dense layers of Qwen2-Audio, the experts of
Qwen3-Omni (the bulk of its 30B parameters). The audio encoder, the audio adaptor, the LM head, the router and the
LoRA-adapted attention stay in bf16. Needs a GPU of compute capability 8.9 or more (L4, L40S, RTX 4090, H100),
PyTorch 2.9 or later (the FP8 kernel transformers downloads needs its Triton) and the kernels package
(pip install "optio-audio-jev[fp8]").
"""
import copy
import os

import torch
import torch.nn as nn

SYSTEM_PROMPT = "You are a helpful assistant."


def chat_messages(backbone, n_audio, text):
    """The chat of one question: system prompt, then the user turn with the clip(s) and the serialized question.
    backbone: "qwen2-audio" or "qwen3-omni" (their chat templates take audio and system content differently).
    Shared by the transformers backbones below and the vLLM engine (optio.vllm), so both build the same prompt."""
    if backbone == "qwen2-audio":
        content = [{"type": "audio", "audio_url": f"audio{i}"} for i in range(n_audio)]
        system = SYSTEM_PROMPT
    else:
        content = [{"type": "audio", "audio": f"audio{i}"} for i in range(n_audio)]
        system = [{"type": "text", "text": SYSTEM_PROMPT}]
    content.append({"type": "text", "text": text})
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


class PromptTooLong(ValueError):
    """A prompt longer than the model's context (max_tokens); index: its row in the batch."""

    def __init__(self, tokens, max_tokens, index):
        super().__init__(f"prompt of {tokens} tokens, longer than the model's {max_tokens}")
        self.tokens, self.max_tokens, self.index = tokens, max_tokens, index


def check_length(attention_mask, max_tokens):
    """Raise PromptTooLong when a row of the batch has more than max_tokens real tokens (None: no limit)."""
    if max_tokens:
        n = attention_mask.sum(1)
        i = int(n.argmax())
        if int(n[i]) > max_tokens:
            raise PromptTooLong(int(n[i]), max_tokens, i)


def last_token_index(attention_mask):
    """Index of the last 1 in each row; works for left or right padding."""
    L = attention_mask.shape[1]
    pos = torch.arange(L, device=attention_mask.device)[None, :].expand_as(attention_mask)
    return (pos * attention_mask.long()).argmax(dim=1)


def env_device_map():
    return os.environ.get("OPTIO_DEVICE_MAP") or None


QUANTIZE = ("fp8",)


def quantization_config(quantize, keep):
    """transformers quantization config for quantize (None or "fp8"); keep: modules left in bf16 (patterns of
    FineGrainedFP8Config.modules_to_not_convert: a prefix, a regex from the start, or a suffix)."""
    if not quantize:
        return None
    if quantize not in QUANTIZE:
        raise ValueError(f"quantize must be one of {QUANTIZE}, got {quantize!r}")
    if tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 9):
        raise RuntimeError(f"quantize='fp8' needs PyTorch 2.9 or later (its FP8 kernel needs Triton 3.5); this is "
                           f"{torch.__version__}")
    if torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 9):
        raise RuntimeError("quantize='fp8' needs a GPU of compute capability 8.9 or more (L4, L40S, RTX 4090, H100); "
                           f"this one is {'.'.join(map(str, torch.cuda.get_device_capability()))}")
    from transformers import FineGrainedFP8Config
    return FineGrainedFP8Config(modules_to_not_convert=list(keep))


class Qwen2AudioBackbone(nn.Module):
    """Qwen2-Audio-7B-Instruct (or a checkpoint with the same architecture, e.g. an exported Optio model)."""

    name = "qwen2-audio"
    default_model_id = "Qwen/Qwen2-Audio-7B-Instruct"
    sharded = False  # True when the model is split over several GPUs by device_map
    fp8_keep = (r".*audio_tower", r".*multi_modal_projector", "lm_head")  # bf16 under quantize="fp8"

    def __init__(self, model_id=None, dtype=torch.bfloat16, attn="sdpa", quantize=None):
        super().__init__()
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

        model_id = model_id or self.default_model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        dm = env_device_map()
        qc = quantization_config(quantize, self.fp8_keep)
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=dtype, attn_implementation=attn, device_map=dm or ("cuda" if qc else None),
            quantization_config=qc)
        self.sharded = dm is not None
        # The LM head (0.64B parameters) is detached: decisions read hidden states only. Kept as a plain
        # attribute (not a parameter) for free-text generation.
        self._unembed = self.model.lm_head.weight.data
        self.model.lm_head = nn.Identity()
        self.core = self.model.model
        self.d_model = self.model.config.text_config.hidden_size
        self.max_tokens = self.model.config.text_config.max_position_embeddings  # context: 8192

    # a model split by device_map stays where accelerate placed it; states are returned on cuda:0
    def to(self, *args, **kwargs):
        return self if self.sharded else super().to(*args, **kwargs)

    def cuda(self, device=None):
        return self if self.sharded else super().cuda(device)

    def _out(self, x):
        return x.to("cuda:0") if self.sharded and x is not None else x

    def drop_unembed(self):
        self._unembed = None

    # ---- input building -------------------------------------------------
    def build_text(self, ex):
        return self.processor.apply_chat_template(chat_messages(self.name, len(ex["audio"]), ex["text"]),
                                                  add_generation_prompt=True, tokenize=False)

    def collate(self, exs):
        """Examples {"audio": [16 kHz float arrays], "text": serialized question} -> left-padded model inputs."""
        texts = [self.build_text(e) for e in exs]
        audios = [a for e in exs for a in e["audio"]]
        self.processor.tokenizer.padding_side = "left"
        return self.processor(text=texts, audio=audios, sampling_rate=16000, return_tensors="pt", padding=True)

    # ---- forward ---------------------------------------------------------
    core_kwargs = {}  # extra keyword arguments of every self.core call

    def states(self, inputs):
        """All final-layer hidden states (B, T, d); for suffix_inputs() rows, the states of the suffix tokens."""
        if "_prefix" in inputs:
            return self._suffix_states(inputs)
        return self._out(self.core(**inputs, use_cache=False, **self.core_kwargs).last_hidden_state)

    # ---- shared-prefix cache: one clip, many questions ---------------------
    # Every question about a clip has the same prompt up to the end of the audio (system prompt, audio tokens);
    # only the question text differs. encode_prefix() runs that shared prefix once and keeps its key/value
    # cache; suffix_inputs() builds a batch of question suffixes that states() runs on top of the cache. The
    # model is causal, so the prefix states do not depend on what follows: the result equals the full forward
    # pass up to floating-point rounding (tests/test_prefix_cache.py). Rows are right-padded so the prefix is
    # aligned across rows; the shared prefix is the longest run of identical leading tokens (found on the
    # tokenized full prompts, so no tokenization boundary is introduced).
    def positions(self, inputs):
        """Position ids of a padded batch: 0, 1, ... over each row's real tokens (B, L)."""
        am = inputs["attention_mask"].long()
        return (am.cumsum(-1) - 1).clamp(min=0)

    @torch.no_grad()
    def encode_prefix(self, exs, device, max_tokens=None):
        audio = exs[0]["audio"]
        assert all(len(e["audio"]) == len(audio) and all(a is b for a, b in zip(e["audio"], audio)) for e in exs), \
            "encode_prefix: every question must be about the same clip(s)"
        inp = self.collate(exs)
        check_length(inp["attention_mask"], max_tokens)
        inp = inp.to(device)
        # right-align: move each row's real tokens to the front (processors may pad on the left whatever the
        # tokenizer's padding side), so the shared prefix sits at the same positions in every row
        order = torch.argsort((inp["attention_mask"] == 0).to(torch.int8), dim=1, stable=True)
        inp["input_ids"] = ids = inp["input_ids"].gather(1, order)
        inp["attention_mask"] = am = inp["attention_mask"].gather(1, order)
        same = (ids == ids[:1]).all(0) & am.bool().all(0)
        P = int(same.long().cumprod(0).sum())
        P = min(P, int(am.sum(1).min()) - 1)  # every row keeps at least its decision token in the suffix
        aid = self.core.config.audio_token_id
        assert P > 0 and not (ids[:, P:] == aid).any(), "encode_prefix: audio tokens past the shared prefix"
        pos = self.positions(inp)
        na = len(audio)
        feats = {k: v[:na] for k, v in inp.items() if k not in ("input_ids", "attention_mask")}
        with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=ids.device.type == "cuda"):
            out = self.core(input_ids=ids[:1, :P], attention_mask=am[:1, :P], position_ids=pos[..., :1, :P],
                            past_key_values=None, use_cache=True, **feats, **self.core_kwargs)
        return {"cache": out.past_key_values, "ids": ids[:, P:], "am": am[:, P:], "pos": pos[..., P:], "P": P}

    def suffix_inputs(self, pre, i, j):
        """Model inputs for questions i..j-1 of an encode_prefix() result; states() continues from the cache."""
        am = pre["am"][i:j]
        S = int(am.sum(1).max())
        cache = copy.deepcopy(pre["cache"])
        cache.batch_repeat_interleave(j - i)
        return {"input_ids": pre["ids"][i:j, :S], "attention_mask": am[:, :S],
                "_prefix": (cache, pre["pos"][..., i:j, :S], pre["P"])}

    def _suffix_states(self, inputs):
        cache, pos, P = inputs["_prefix"]
        ids, am = inputs["input_ids"], inputs["attention_mask"]
        full = torch.cat([am.new_ones(am.shape[0], P), am], 1)
        out = self.core(input_ids=ids, attention_mask=full, position_ids=pos, past_key_values=cache, use_cache=True,
                        **self.core_kwargs)
        return self._out(out.last_hidden_state)

    def forward(self, inputs):
        """The state at the decision position, h (B, d)."""
        H = self.states(inputs)
        idx = last_token_index(inputs["attention_mask"])
        return H[torch.arange(H.shape[0], device=H.device), idx]

    # ---- trainable-parameter selection ----------------------------------
    def lora_targets(self, train_encoder=False):
        lm = r".*language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
        if train_encoder:
            return rf"({lm})|(.*audio_tower\..*\.(q_proj|k_proj|v_proj|out_proj|fc1|fc2)$)"
        return lm

    def adaptor_modules(self):
        return [self.core.multi_modal_projector]


class Qwen3OmniBackbone(Qwen2AudioBackbone):
    """Qwen3-Omni-30B-A3B-Instruct, thinker only (the talker and code2wav are not built).

    In bf16 the thinker needs one 80 GB GPU (or OPTIO_DEVICE_MAP=balanced over several smaller ones). Experts are
    fused parameters, so LoRA targets attention (and dense MLPs, if any); the router and experts stay frozen.
    """

    name = "qwen3-omni"
    default_model_id = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    # bf16 under quantize="fp8": everything but the experts (attention carries the LoRA adapters)
    fp8_keep = (r".*audio_tower", r".*visual", r".*self_attn", r".*mlp\.gate", r".*shared_expert", "lm_head")

    def __init__(self, model_id=None, dtype=torch.bfloat16, attn="sdpa", device_map="cuda", quantize=None):
        nn.Module.__init__(self)
        from transformers import AutoConfig, Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

        model_id = model_id or self.default_model_id
        self.processor = Qwen3OmniMoeProcessor.from_pretrained(model_id)
        config = AutoConfig.from_pretrained(model_id)
        config.enable_audio_output = False
        dm = env_device_map()
        full = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            model_id, config=config, torch_dtype=dtype, attn_implementation=attn, device_map=dm or device_map,
            quantization_config=quantization_config(quantize, self.fp8_keep))
        self.sharded = dm is not None
        self.model = full.thinker
        self._unembed = self.model.lm_head.weight.data
        self.model.lm_head = nn.Identity()
        self.core = self.model.model
        self.d_model = self.model.config.text_config.hidden_size
        self.max_tokens = self.model.config.text_config.max_position_embeddings  # context: 65536

    def build_text(self, ex):
        return self.processor.apply_chat_template(chat_messages(self.name, len(ex["audio"]), ex["text"]),
                                                  add_generation_prompt=True, tokenize=False)

    core_kwargs = {"output_router_logits": False}

    def positions(self, inputs):
        """3D (time, height, width) rotary positions of the thinker (3, B, L), computed as its own forward pass
        does; audio positions follow the clip's timing."""
        fam = inputs.get("feature_attention_mask")
        pos, _ = self.core.get_rope_index(inputs["input_ids"], None, None, inputs["attention_mask"], False,
                                          fam.sum(1) if fam is not None else None, None)
        return pos

    def lora_targets(self, train_encoder=False):
        # decoder attention (every decoder layer is MoE, so the mlp.* branch matches nothing; listing modules
        # instead would make peft wrap the fused experts). With peft 0.21 / transformers 5.22, injecting this
        # pattern also adapts the audio encoder's q/k/v projections (96 of 288 adapted modules); the released
        # Optio-Qwen3-Omni-30B-A3B was trained that way and its adapter.safetensors includes them.
        lm = r".*language_model\..*\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$"
        if train_encoder:
            return rf"({lm})|(.*audio_tower\.layers\..*\.(q_proj|k_proj|v_proj|out_proj|fc1|fc2)$)"
        return lm

    def adaptor_modules(self):
        at = self.core.audio_tower
        return [at.proj1, at.proj2]


BACKBONES = {"qwen2-audio": Qwen2AudioBackbone, "qwen3-omni": Qwen3OmniBackbone}
