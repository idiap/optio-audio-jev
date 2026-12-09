# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""OptioVLLM: the decision API of optio.OptioModel (predict, describe) on vLLM.

    model = OptioVLLM.from_pretrained("idiap/Optio-Qwen3-Omni-30B-A3B", gpu_memory_utilization=0.9)
    model.predict("clip.wav", {"scene": {"type": "choice", "instructions": "...", "criteria": [...]}})
    model.predict_batch([(clip_a, questions_a), (clip_b, questions_b), ...])   # one vLLM call for all

Questions, prompts and answers are those of optio.api (build_rows, serialize, format_answer), so a response has the
same fields as OptioModel.predict; probabilities agree up to bf16 noise (docs/serving.md). Keyword arguments of
from_pretrained go to vllm.LLM (gpu_memory_utilization, tensor_parallel_size, max_model_len, ...).
Text generation is not available: a vLLM instance either pools (decisions) or generates.
"""
import numpy as np

from ..api import DecisionError, _audio_list, build_rows, default_info, format_answer
from ..backbone import chat_messages
from ..prompts import serialize
from . import HOP, MAX_AUDIO_S, MAX_CLIPS, engine_args

SR = 16000


def option_probs(z, qtype, temperature=None):
    """Option logits of one question (one per [OPT], in prompt order) -> the probabilities optio.api reads:
    choice / score: softmax over the options or levels; noul: P(yes) = sigmoid(z_yes - z_no) (options no, yes).
    temperature: {type: T} from optio-calibrate, as optio.readouts.apply_temperature. Pure; unit-tested."""
    z = np.asarray(z, dtype=np.float64)
    t = float((temperature or {}).get(qtype) or 1.0)
    if qtype == "noul":
        return float(1 / (1 + np.exp(-(z[1] - z[0]) / t)))
    z = z / t
    e = np.exp(z - z.max())
    return e / e.sum()


class OptioVLLM:
    """An exported Optio model on vLLM, with the decision API of optio.OptioModel."""

    def __init__(self, llm, processor, cfg, name=None):
        from ..model import public_name, prompt_cfg
        self.llm, self.processor, self.cfg = llm, processor, cfg
        self.name = name or public_name(cfg)
        self.prompt = prompt_cfg(cfg)
        self.backbone = cfg["backbone"]
        self.max_audio_s = MAX_AUDIO_S.get(self.backbone)
        self.temperature = cfg.get("temperature")

    @classmethod
    def from_pretrained(cls, path_or_repo, name=None, revision=None, **llm_kwargs):
        """Hub id (e.g. idiap/Optio-Qwen2-Audio-7B) or export folder; llm_kwargs override engine_args()."""
        import os
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")  # workers load the plugin themselves
        from transformers import AutoProcessor
        from vllm import LLM
        cfg, kw = engine_args(path_or_repo, revision)
        kw.update(llm_kwargs)
        processor = AutoProcessor.from_pretrained(kw["model"])  # chat template only; audio is processed by vLLM
        return cls(LLM(**kw), processor, cfg, name)

    def describe(self):
        """Public facts behind the model id for /v1/models (as OptioModel.describe), plus the backend."""
        d = {"readout": "Optio", "backend": "vllm"}
        if self.cfg.get("base_model"):
            d["base_model"] = self.cfg["base_model"]
        if self.temperature:
            d["temperature"] = self.temperature
        return d

    def _prompt(self, clips, row):
        text = self.processor.apply_chat_template(
            chat_messages(self.backbone, len(clips), serialize(row, **self.prompt)),
            add_generation_prompt=True, tokenize=False)
        return {"prompt": text, "multi_modal_data": {"audio": [(c, SR) for c in clips]}}

    def _clips(self, state):
        clips = _audio_list(state)
        if len(clips) > MAX_CLIPS:
            raise DecisionError(f"at most {MAX_CLIPS} audio clips per question with the vLLM backend", "invalid_request")
        if self.max_audio_s:
            clips = [c[: int(self.max_audio_s * SR)] for c in clips]
        if self.backbone == "qwen3-omni":
            # Same audio frames (and tokens) as transformers, used in training: there, clips of one question are padded
            # to the longest, which keeps the last partial 160-sample frame of the shorter clips but drops it for the
            # longest; vLLM pads every clip up to a whole frame, so the longest clip loses its < 10 ms tail here
            m = max(len(c) for c in clips)
            clips = [c[: len(c) - len(c) % HOP] if len(c) == m and len(c) > HOP else c for c in clips]
        return clips

    def predict(self, state, questions):
        return self.predict_batch([(state, questions)])[0]

    def predict_batch(self, requests):
        """[(state, questions), ...] -> [response, ...], all questions of all requests in one vLLM call."""
        jobs, prompts = [], []
        for state, questions in requests:
            rows, meta = build_rows(questions)
            clips = self._clips(state)
            run = [m for m in meta if m["row"] is not None]
            jobs.append((meta, run))
            prompts += [self._prompt(clips, rows[m["row"]]) for m in run]
        outs = self.llm.encode(prompts, pooling_task="token_classify", use_tqdm=False) if prompts else []
        res, i = [], 0
        for meta, run in jobs:
            answers, tokens = {}, 0
            for m, o in zip(run, outs[i:i + len(run)]):
                z = o.outputs.data.float().flatten().tolist()
                if len(z) != m["n"]:
                    raise RuntimeError(f"{m['qid']}: {len(z)} option logits for {m['n']} options")
                answers[m["qid"]] = format_answer(m, option_probs(z, m["type"], self.temperature))
                tokens += len(o.prompt_token_ids)
            i += len(run)
            for m in meta:
                if m["row"] is None:
                    answers[m["qid"]] = format_answer(m, None)
            res.append({"model": self.name, "answers": {m["qid"]: answers[m["qid"]] for m in meta},
                        "usage": {"input_tokens": tokens, "output_tokens": 0}, "warnings": [],
                        "info": default_info(meta)})
        return res

    def generate(self, *args, **kwargs):
        raise DecisionError("text generation is not available with the vLLM backend (serve the model with "
                            "transformers for /v1/generate)", "generation_unavailable")
