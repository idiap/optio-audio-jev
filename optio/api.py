# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Python API for decisions about audio, in the question format of Jev's System One API.

    from optio import OptioModel
    model = OptioModel.from_pretrained("idiap/Optio-Qwen2-Audio-7B")   # Hub id, export folder or training run
    result = model.predict("clip.wav", {
        "scene":   {"type": "choice", "instructions": "In which acoustic scene was this recorded?",
                    "criteria": ["a cafe", "a park", "inside a bus"]},
        "quality": {"type": "score", "instructions": "How would you rate the overall quality of the speech?",
                    "criteria": ["bad", "poor", "fair", "good", "excellent"]},
        "laugh":   {"type": "noul", "instructions": "Is someone laughing?"},
    })
    result["answers"]["scene"]["choice"]       # "a cafe"
    result["answers"]["laugh"]["noul"]         # P(yes)

Questions, answers and usage follow Jev's System One schema (POST /v1/systemone; the HTTP server is
optio/server.py, the request handler is systemone() below). Audio, which that protocol does not define, comes in
through "assets", like the protocol's images (see systemone()).

Request: questions keyed by id, each with "type" (choice / score / noul = yes/no), "instructions" (the question)
and "criteria"; the state is the audio: a path, a 1-D float array at 16 kHz, a list of those (multi-clip
questions, e.g. two clips for speaker verification), or {"array": ..., "sampling_rate": sr} ("audio" also accepted).
  choice  criteria: list of option texts, or {key: description} (option text "key: description", or just "key"
          when the description is empty); the answer is the key. Any number of options with Optio.
  score   criteria: ordered list, lowest first, or ordered {level: description}; 2..10 levels.
          Optional "range": [lo, hi] for "value" = lo + (hi - lo) * score / (K - 1) (e.g. MOS); when absent,
          [1, K] is used (level i is worth i + 1) and noted in "info".
  choice  with a single option: answered without running the model (that option, probability 1), noted in "info".
  noul    optional criteria {"true": ..., "false": ...}: "true" is stated in the prompt ("yes means: ..."), as in
          training; "false" has no place in the prompt, so it is accepted but not used (noted in "info").
  Invalid questions raise DecisionError (HTTP 422 in the server).
Response:
  {"model": name, "answers": {qid: {...}}, "usage": {"input_tokens": t, "output_tokens": 0},
   "warnings": [...], "info": [...]}   (output_tokens is 0: the decision is read without generating text)
  choice: type, choice, probabilities {key: p}, confidence = (p_max - 1/K) / (1 - 1/K) (0 at chance, 1 when sure)
  score:  type, score (expected level index, 0..K-1), legend {"0": c0, ...}, probabilities {"0": p, ...},
          confidence = 1 - E|level - most likely level| / the same for a uniform distribution, value, range
  noul:   type, noul (P(yes); the answer is yes when >= 0.5), confidence = |2 P(yes) - 1| = |P(yes) - P(no)|, in
          the answer given, yes or no (a choice between two options; an extra field: System One has none for noul)
  confidence is in the answer given, 0 at chance and 1 when sure; it is not a probability.
  The confidences are those of transformers' decision models (transformers serve), so both servers agree.
  warnings: anything that can make an answer wrong (Jev head: options beyond its trained rows); info: defaults.
All questions about one state are answered in batched forward passes of up to OptioModel.chunk questions (one
row per question: each question has its own prompt). The chunk starts at 16 and halves on out-of-memory.
"""
import base64
import binascii
import io
import json
import logging
import re
from pathlib import Path

import numpy as np
import torch

from .backbone import PromptTooLong, check_length
from .prompts import serialize
from .readouts import MAX_CHOICE, MAX_SCORE, PRIM_ID, apply_temperature, masked_log_softmax

SR = 16000
log = logging.getLogger(__name__)


class DecisionError(ValueError):
    """An invalid or unsupported request (HTTP 422 in optio/server.py; code as in the Jev error body)."""

    def __init__(self, message, code="invalid_request"):
        super().__init__(message)
        self.code = code


def _text(x):
    """Jev allows strings, objects or arrays for instructions / descriptions; non-strings become compact JSON."""
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def _resample(x, sr):
    if sr == SR:
        return x
    from scipy.signal import resample_poly
    g = np.gcd(int(sr), SR)
    return resample_poly(x, SR // g, int(sr) // g).astype(np.float32)


def _audio_list(state):
    """state -> list of mono float32 arrays at 16 kHz. A path, an array at 16 kHz, {"array" (or "audio"),
    "sampling_rate"}, or a list of them (one clip each)."""
    if isinstance(state, dict):  # one rate for its clip(s)
        clips = state["array"] if "array" in state else state["audio"]
        sr0 = state.get("sampling_rate", SR)
        state = [{"array": c, "sampling_rate": sr0} for c in (clips if isinstance(clips, (list, tuple)) else [clips])]
    items = state if isinstance(state, (list, tuple)) else [state]
    out = []
    for a in items:
        sr = SR
        if isinstance(a, dict):
            sr = a.get("sampling_rate", SR)
            a = a["array"] if "array" in a else a["audio"]
        if isinstance(a, (str, Path)):
            import soundfile as sf
            x, fsr = sf.read(str(a), dtype="float32", always_2d=True)
            out.append(_resample(x.mean(1), fsr))
        else:
            x = np.asarray(a, dtype=np.float32)
            out.append(_resample(x.mean(-1) if x.ndim == 2 else x, sr))
    if not out:
        raise DecisionError("no audio in state", "audio_required")
    return out


def _options(criteria):
    """choice criteria -> (keys, option texts)."""
    if isinstance(criteria, dict):
        keys = list(criteria)
        return keys, [f"{k}: {_text(v)}" if v else str(k) for k, v in criteria.items()]
    keys = [str(c) for c in criteria]
    return keys, keys


def build_rows(questions):
    """Jev questions -> (manifest-like rows, per-question metadata). Pure; unit-tested.
    meta[i]["row"] is the index of the question's row, or None when it is answered without the model
    (single-option Choice); meta[i]["notes"] go to the response's "info"."""
    if not isinstance(questions, dict) or not questions:
        raise DecisionError("questions must be a non-empty object keyed by question id")
    rows, meta = [], []
    for qid, q in questions.items():
        if not isinstance(q, dict) or "type" not in q or "instructions" not in q:
            raise DecisionError(f"{qid}: a question needs 'type' and 'instructions'")
        t = q["type"]
        instr = _text(q["instructions"])
        notes = []
        if t == "choice":
            if not q.get("criteria"):
                raise DecisionError(f"{qid}: choice needs non-empty 'criteria'")
            keys, texts = _options(q["criteria"])
            if len(texts) == 1:
                meta.append({"qid": qid, "type": t, "keys": keys, "n": 1, "row": None,
                             "notes": [f"{qid}: a single option, answered without the model"]})
                continue
            rows.append({"primitive": "choice", "question": instr, "candidates": texts})
            meta.append({"qid": qid, "type": t, "keys": keys, "n": len(texts), "row": len(rows) - 1, "notes": notes})
        elif t == "score":
            c = q.get("criteria")
            if not c:
                raise DecisionError(f"{qid}: score needs 'criteria' (ordered levels, lowest first)")
            crit = [_text(x) for x in c]
            texts = [f"{x} ({_text(v)})" if v else str(x) for x, v in c.items()] if isinstance(c, dict) else crit
            k = len(crit)
            if not 2 <= k <= MAX_SCORE:
                raise DecisionError(f"{qid}: score needs 2..{MAX_SCORE} levels, got {k}")
            rows.append({"primitive": "score", "question": instr, "levels": k,
                         "criteria": ", ".join(f"{i} = {t}" for i, t in enumerate(texts))})
            rng = q.get("range")
            meta.append({"qid": qid, "type": t, "legend": crit, "n": k, "row": len(rows) - 1, "notes": notes,
                         "range": list(rng) if rng is not None else [1, k], "range_default": rng is None})
        elif t == "noul":
            crit = q.get("criteria") or {}
            if not isinstance(crit, dict) or set(crit) - {"true", "false"}:
                raise DecisionError(f"{qid}: noul criteria must be an object with optional 'true' / 'false'")
            tm = _text(crit["true"]) if crit.get("true") else q.get("true_meaning")
            if crit.get("false"):
                notes.append(f"{qid}: criteria.false is accepted but not stated in the prompt (the model was "
                             "trained with a description of 'yes' only)")
            rows.append({"primitive": "noul", "question": instr, "true_meaning": tm})
            meta.append({"qid": qid, "type": t, "n": 2, "row": len(rows) - 1, "notes": notes})
        else:
            raise DecisionError(f"{qid}: unknown question type {t!r} (choice, score, noul)")
    return rows, meta


def format_answer(m, probs):
    """Readout probabilities for one question -> answer dict. Pure; unit-tested."""
    if m["type"] == "noul":
        p = float(probs)
        return {"type": "noul", "noul": round(p, 4), "confidence": round(abs(2 * p - 1), 4)}  # = a 2-option choice
    if m["type"] == "choice" and m["n"] == 1:
        return {"type": "choice", "choice": m["keys"][0], "probabilities": {m["keys"][0]: 1.0}, "confidence": 1.0}
    p = np.asarray(probs, dtype=np.float64)[: m["n"]]
    if m["type"] == "choice":
        k = m["n"]
        conf = max(0.0, (float(p.max()) - 1 / k) / (1 - 1 / k))
        return {"type": "choice", "choice": m["keys"][int(p.argmax())],
                "probabilities": {k: round(float(x), 4) for k, x in zip(m["keys"], p)},
                "confidence": round(conf, 4)}
    k = m["n"]
    s = float((p * np.arange(k)).sum())
    levels = np.arange(k)
    dist = float((p * np.abs(levels - int(p.argmax()))).sum())
    uniform = float(np.abs(levels - (k - 1) / 2).mean())
    conf = max(0.0, 1 - dist / uniform)
    out = {"type": "score", "score": round(s, 4), "legend": {str(i): c for i, c in enumerate(m["legend"])},
           "probabilities": {str(i): round(float(x), 4) for i, x in enumerate(p)},
           "confidence": round(conf, 4)}
    lo, hi = m["range"]
    out.update(value=round(lo + (hi - lo) * s / (k - 1), 4), range=[lo, hi])
    return out


def default_info(meta):
    out = []
    for m in meta:
        if m.get("range_default"):
            out.append(f"{m['qid']}: no score range given, using [1, {m['n']}] from the {m['n']} criteria")
        out += m.get("notes", [])
    return out


def limit_warnings(meta, trained):
    w = []
    if trained is None:  # Optio: no fixed-size rows
        return w
    for m in meta:
        if m["type"] == "choice" and m["n"] > trained["choice"]:
            w.append(f"{m['qid']}: {m['n']} options but the Choice head was trained on {trained['choice']}; "
                     f"options {trained['choice'] + 1}+ get a constant, input-independent logit")
        if m["type"] == "score" and m["n"] != trained["score"]:
            w.append(f"{m['qid']}: {m['n']} levels but the Score head was trained on {trained['score']}; "
                     "its levels keep their trained meaning whatever the prompt states")
    return w


class OptioModel:
    """A loaded decision model (Optio, or the Jev head baseline): predict() for decisions, generate() for text."""

    chunk = 16  # questions per forward pass; halved (and kept) when a pass runs out of GPU memory
    prefix_cache = False  # run the clip's shared prompt prefix once per request (backbone.encode_prefix)
    temperature = None    # {type: T} from optio-calibrate (set from the model's config)
    quantize = None       # "fp8" when loaded with quantize="fp8"

    def __init__(self, bb, head, cfg, name=None):
        from .model import prompt_cfg, public_name
        self.bb, self.head, self.cfg = bb, head, cfg
        self.name = name or public_name(cfg)
        self.prompt = prompt_cfg(cfg)
        self.trained = head.trained_rows()
        self.temperature = cfg.get("temperature")  # {type: T} from optio-calibrate, or None

    @classmethod
    def from_pretrained(cls, path_or_repo, device="cuda", name=None, revision=None, weights="best_weights.pt",
                        quantize=None):
        """Hub id (e.g. idiap/Optio-Qwen2-Audio-7B), export folder or training run folder. quantize="fp8": FP8
        weights for the language model: less memory, slower (optio.backbone.quantization_config)."""
        from .model import load_model
        bb, head, cfg = load_model(path_or_repo, device, weights=weights, revision=revision, quantize=quantize)
        model = cls(bb, head, cfg, name)
        model.quantize = quantize
        return model

    def describe(self):
        """Public facts behind the model id for /v1/models: base checkpoint and readout."""
        from .model import readout_name
        d = {"readout": {"optio": "Optio", "jev": "Jev head"}[readout_name(self.cfg)]}
        base = self.cfg.get("base_model") or self.cfg.get("model_id")
        if base:
            d["base_model"] = base
        if self.temperature:
            d["temperature"] = self.temperature
        if self.quantize:
            d["quantize"] = self.quantize
        return d

    def _forward(self, exs):
        """Choice/Score/Noul probabilities for a list of rows, in chunks of self.chunk rows. On CUDA OOM the
        chunk is halved and retried (down to 1 row; then the error propagates). Answers do not depend on it."""
        dev = next(self.head.parameters()).device
        out, tokens, i = [], 0, 0
        max_tokens = getattr(self.bb, "max_tokens", None)
        try:
            pre = self.bb.encode_prefix(exs, dev, max_tokens) if self.prefix_cache and len(exs) > 1 else None
        except PromptTooLong as e:
            raise self._too_long(e, exs[e.index])
        if pre is not None and max_tokens:
            try:  # the questions' text comes after the shared prefix: check the full prompts before running them
                check_length(torch.cat([pre["am"].new_ones(pre["am"].shape[0], pre["P"]), pre["am"]], 1), max_tokens)
            except PromptTooLong as e:
                raise self._too_long(e, exs[e.index])
        while i < len(exs):
            part = exs[i:i + self.chunk]
            try:
                if pre is None:
                    inputs = self.bb.collate(part)
                    if max_tokens:
                        try:
                            check_length(inputs["attention_mask"], max_tokens)
                        except PromptTooLong as e:
                            raise self._too_long(e, part[e.index])
                    inputs = inputs.to(dev)
                else:
                    inputs = self.bb.suffix_inputs(pre, i, i + len(part))
                mask = inputs.get("attention_mask") if hasattr(inputs, "get") else None
                n = torch.tensor([e["n"] for e in part], device=dev)
                o = apply_temperature(self.head.readout(self.bb, inputs, n, [e["prim"] for e in part]),
                                      self.temperature)
                pc = masked_log_softmax(o["choice"], n)[0].exp().cpu().numpy()
                ps = masked_log_softmax(o["score"], n)[0].exp().cpu().numpy()
                pn = torch.sigmoid(o["noul"]).cpu().numpy()
            except torch.cuda.OutOfMemoryError:
                if len(part) == 1:
                    raise
                inputs = o = None
                torch.cuda.empty_cache()
                self.chunk = max(1, len(part) // 2)
                print(f"out of GPU memory on {len(part)} questions: chunk size now {self.chunk}", flush=True)
                continue
            tokens += int(mask.sum()) if mask is not None else 0
            if pre is not None:
                tokens += pre["P"] * len(part)  # input_tokens counts each question's full prompt either way
            out += [{"choice": pc[b], "score": ps[b], "noul": pn[b]} for b in range(len(part))]
            i += len(part)
        return out, tokens

    @staticmethod
    def _too_long(e, ex):
        return DecisionError(f"{ex['id']}: the prompt (audio, question and options) is {e.tokens} tokens, more than "
                             f"the {e.max_tokens} this model reads", "prompt_too_long")

    @torch.no_grad()
    def predict(self, state, questions):
        rows, meta = build_rows(questions)
        if self.trained is not None:  # fixed-size Jev head
            for m in meta:
                if m["type"] == "choice" and m["n"] > MAX_CHOICE:
                    raise DecisionError(f"{m['qid']}: this model's Choice head has {MAX_CHOICE} slots, "
                                        f"got {m['n']} options", "too_many_options")
        audio = _audio_list(state)
        answers, tokens = {}, 0
        run = [m for m in meta if m["row"] is not None]
        if run:
            exs = [{"id": m["qid"], "prim": PRIM_ID[rows[m["row"]]["primitive"]], "audio": audio,
                    "text": serialize(rows[m["row"]], **self.prompt), "n": m["n"]} for m in run]
            probs, tokens = self._forward(exs)
            for m, p in zip(run, probs):
                answers[m["qid"]] = format_answer(m, p[m["type"]])
        for m in meta:
            if m["row"] is None:
                answers[m["qid"]] = format_answer(m, None)
        answers = {m["qid"]: answers[m["qid"]] for m in meta}  # request order
        info = default_info(meta)
        for i in info:
            log.info(i)
        return {"model": self.name, "answers": answers, "usage": {"input_tokens": tokens, "output_tokens": 0},
                "warnings": limit_warnings(meta, self.trained), "info": info}

    @torch.no_grad()
    def generate(self, audio, prompt, max_new_tokens=256):
        """Free text from the same fine-tuned backbone through its original LM head (greedy): the readout never
        touches the LM head, so this shows what generation ability the backbone kept (generate_batch)."""
        dev = next(self.head.parameters()).device
        (text, n_in, n_out), = generate_batch(self.bb, [{"audio": _audio_list(audio), "text": prompt}],
                                              max_new_tokens, dev)
        return {"model": self.name, "text": text, "usage": {"input_tokens": n_in, "output_tokens": n_out}}


@torch.no_grad()
def generate_batch(bb, exs, max_new_tokens=256, dev="cuda"):
    """Greedy free-text answers [(text, input_tokens, output_tokens)] for examples {"audio": [clips], "text": prompt}
    (left-padded batch). The backbone's original LM head (bb._unembed) is swapped in only for this call and removed
    again: the decision path never computes vocabulary logits. Used by the server (/v1/generate) and
    scripts/generation_eval.py (fine-tuned and untouched base models alike)."""
    if bb._unembed is None:
        raise DecisionError("this model was loaded without its LM head", "generation_unavailable")
    if bb._unembed.device != torch.device(dev):  # kept on the CPU when the model was moved after loading (Qwen2)
        bb._unembed = bb._unembed.to(dev)
    w = bb._unembed

    class _LMHead(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.linear(x.to(w.device, w.dtype), w)  # last layer may sit on another GPU

    inputs = bb.collate(exs)
    max_tokens = getattr(bb, "max_tokens", None)
    if max_tokens:
        try:
            check_length(inputs["attention_mask"], max_tokens - max_new_tokens)
        except PromptTooLong as e:
            raise DecisionError(f"the prompt is {e.tokens} tokens; with {max_new_tokens} new tokens it exceeds the "
                                f"{max_tokens} this model reads", "prompt_too_long")
    inputs = inputs.to(dev)
    tok = bb.processor.tokenizer
    # stop at the end of the assistant turn: the Qwen3-Omni thinker's own generation config has no stop token
    stop = [i for i in {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id} if isinstance(i, int) and i >= 0]
    pad = tok.pad_token_id if tok.pad_token_id is not None else stop[0]
    saved, bb.model.lm_head = bb.model.lm_head, _LMHead()
    try:
        # same autocast as the readout (head.py): trained adaptor / LoRA weights are fp32, the backbone bf16
        with torch.autocast(torch.device(dev).type, dtype=torch.bfloat16, enabled=torch.device(dev).type == "cuda"):
            out = bb.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                    eos_token_id=stop, pad_token_id=pad)
    finally:
        bb.model.lm_head = saved
    seq = out.sequences if hasattr(out, "sequences") else out
    L = inputs["input_ids"].shape[1]
    res = []
    for b in range(seq.shape[0]):
        new = seq[b, L:].tolist()
        n = next((i for i, t in enumerate(new) if t in stop), len(new))
        res.append((tok.decode(new[:n], skip_special_tokens=True).strip(), int(inputs["attention_mask"][b].sum()), n))
    return res


# ---- Jev System One request handling (HTTP in optio/server.py) ----
MAX_QUESTIONS = 128         # per request
MAX_ASSET_BYTES = 32 << 20  # per decoded audio asset
AUDIO_FORMATS = {"wav", "flac", "ogg", "mp3"}


def decode_assets(assets):
    """Jev "assets" ({key: {"type": "audio", "format", "data_base64"}}) -> {key: (float32 mono, sr)}.
    Audio is this model's extension of the protocol's image assets (same fields; type "audio")."""
    import soundfile as sf
    out = {}
    for key, a in (assets or {}).items():
        if not isinstance(a, dict) or a.get("type", "audio") != "audio":
            raise DecisionError(f"asset {key!r}: only audio assets are supported", "unsupported_asset")
        fmt = str(a.get("format", "")).lower()
        if fmt not in AUDIO_FORMATS:
            raise DecisionError(f"asset {key!r}: format must be one of {sorted(AUDIO_FORMATS)}", "unsupported_asset")
        try:
            raw = base64.b64decode(a["data_base64"], validate=True)
        except (KeyError, binascii.Error, TypeError):
            raise DecisionError(f"asset {key!r}: data_base64 missing or not valid base64", "invalid_asset")
        if len(raw) > MAX_ASSET_BYTES:
            raise DecisionError(f"asset {key!r}: larger than {MAX_ASSET_BYTES >> 20} MiB", "invalid_asset")
        try:
            x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        except Exception as e:  # noqa: BLE001 (any decoder failure is the client's data)
            raise DecisionError(f"asset {key!r}: could not decode {fmt} audio ({e})", "invalid_asset")
        out[key] = (x.mean(1), sr)
    return out


def _mmss(seconds):
    s = int(round(seconds))
    return f"{s // 60}:{s % 60:02d}"


def resolve_state(state, audio_assets, max_seconds=None):
    """Jev state -> list of 16 kHz clips. The state references audio assets by key: the key itself, a list of
    keys, or a text containing keys (clips in order of appearance; the rest of the text is not used, noted in
    info). max_seconds: longest clip accepted (optio-serve --max-audio-seconds), else DecisionError
    "audio_too_long". Pure; unit-tested. Returns (clips, info)."""
    info = []
    if isinstance(state, list):
        parts = [_text(x) for x in state]
    elif isinstance(state, str):
        parts = [state]
    else:
        parts = [_text(state)]
    keys = []
    for p in parts:
        if p in audio_assets:
            keys.append(p)
            continue
        found = sorted(((m.start(), k) for k in audio_assets for m in re.finditer(re.escape(k), p)))
        if found:
            keys += [k for _, k in found]
            info.append("state: only the referenced audio is used; the surrounding text is not part of the prompt")
        elif p.strip():
            info.append("state: text without an audio reference is not used (this model decides about audio)")
    if not keys:
        raise DecisionError("state must reference at least one audio asset by its key", "audio_required")
    unused = set(audio_assets) - set(keys)
    if unused:
        raise DecisionError(f"assets not referenced in state: {sorted(unused)}", "invalid_request")
    if max_seconds:
        for k in dict.fromkeys(keys):
            x, sr = audio_assets[k]
            if len(x) / sr > max_seconds:
                raise DecisionError(f"clip {k!r} is {_mmss(len(x) / sr)} long; this server accepts clips up to "
                                    f"{_mmss(max_seconds)}", "audio_too_long")
    return [_resample(*audio_assets[k]) for k in keys], info


MAX_GEN_TOKENS = 512


def generate_request(model, request, model_names=(), max_audio_seconds=None):
    """POST /v1/generate {"model", "state", "assets", "prompt", "max_new_tokens"?} -> (status, {"model", "text",
    "usage", "info"}): the backbone's own text answer (LM head), next to the decision readout."""
    try:
        if not isinstance(request, dict):
            raise DecisionError("request body must be a JSON object")
        for f in ("model", "state", "prompt"):
            if f not in request:
                raise DecisionError(f"missing required field {f!r}")
        if request["model"] not in {model.name, *model_names}:
            return 404, {"error": {"code": "model_not_found", "message": f"unknown model {request['model']!r}"}}
        prompt = _text(request["prompt"]).strip()
        if not prompt:
            raise DecisionError("prompt is empty")
        n = request.get("max_new_tokens", 256)
        if not isinstance(n, int) or not 1 <= n <= MAX_GEN_TOKENS:
            raise DecisionError(f"max_new_tokens must be an integer in 1..{MAX_GEN_TOKENS}")
        clips, info = resolve_state(request["state"], decode_assets(request.get("assets")), max_audio_seconds)
        res = model.generate(clips, prompt, n)
        res["model"] = request["model"]
        res["info"] = info
        return 200, res
    except DecisionError as e:
        return 422, {"error": {"code": e.code, "message": str(e)}}


def systemone(model, request, model_names=(), max_audio_seconds=None, max_questions=MAX_QUESTIONS):
    """One Jev System One request (dict) -> (HTTP status, response dict). Pure apart from model.predict."""
    try:
        if not isinstance(request, dict):
            raise DecisionError("request body must be a JSON object")
        for f in ("model", "state", "questions"):
            if f not in request:
                raise DecisionError(f"missing required field {f!r}")
        if request["model"] not in {model.name, *model_names}:
            return 404, {"error": {"code": "model_not_found", "message": f"unknown model {request['model']!r}"}}
        if request.get("images"):
            raise DecisionError("images are not supported by this model", "unsupported_input")
        q = request["questions"]
        if isinstance(q, dict) and len(q) > max_questions:
            raise DecisionError(f"at most {max_questions} questions per request on this server")
        clips, info = resolve_state(request["state"], decode_assets(request.get("assets")), max_audio_seconds)
        res = model.predict(clips, q)
        res["model"] = request["model"]
        res["info"] = info + res["info"]
        return 200, res
    except DecisionError as e:
        return 422, {"error": {"code": e.code, "message": str(e)}}
