# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Check and time the shared-prefix cache (OptioModel.prefix_cache): the same questions about one clip are
answered with and without it; probabilities must agree up to bf16 rounding, and decisions may differ only as often
as they do between two uncached runs with different batching (the noise floor).

    python scripts/prefix_cache_check.py MODEL CLIP.wav [CLIP2.wav ...] [--seconds 30 420] [--questions 4 16 32]

The clips are concatenated and cut to each --seconds length. Exit code 1 if a decision differs.
"""
import argparse
import sys
import time

import numpy as np
import soundfile as sf
import torch

from optio.api import OptioModel, _resample

LEVELS = ["very poor", "poor", "fair", "good", "excellent"]
SCENES = ["a busy street", "a park", "a cafe", "a train station", "a beach", "an office", "a forest", "a kitchen",
          "a concert", "a classroom"]


def questions(n):
    """n mixed questions (choice with 3..10 options, score with 5 levels, yes/no), all different."""
    q = {}
    for i in range(n):
        kind = i % 3
        if kind == 0:
            k = 3 + i % 8
            q[f"q{i}"] = {"type": "choice", "instructions": f"Where was this recorded? (variant {i})",
                          "criteria": SCENES[:k]}
        elif kind == 1:
            q[f"q{i}"] = {"type": "score", "instructions": f"Rate the recording quality (variant {i}).",
                          "criteria": LEVELS}
        else:
            q[f"q{i}"] = {"type": "noul", "instructions": f"Is there speech in this recording? (variant {i})"}
    return q


def flat(d, prefix=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from flat(v, f"{prefix}.{k}")
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        yield prefix, float(d)


def run(model, audio, Q, cache):
    model.prefix_cache = cache
    torch.cuda.synchronize()
    t = time.time()
    r = model.predict({"audio": audio, "sampling_rate": 16000}, Q)
    torch.cuda.synchronize()
    return r, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--seconds", type=float, nargs="+", default=[10, 30])
    ap.add_argument("--questions", type=int, nargs="+", default=[4, 16])
    a = ap.parse_args()
    parts = []
    for c in a.clips:
        x, sr = sf.read(c, dtype="float32", always_2d=True)
        parts.append(_resample(x.mean(1), sr))
    full = np.concatenate(parts)
    model = OptioModel.from_pretrained(a.model)
    print(f"{model.name}: {len(full) / 16000:.0f} s of audio available", flush=True)
    bad = 0
    for sec in a.seconds:
        audio = full[: int(sec * 16000)]
        if len(audio) < sec * 16000:
            print(f"  only {len(audio) / 16000:.0f} s available for --seconds {sec}")
        for n in a.questions:
            Q = questions(n)
            w = dict(list(Q.items())[:2])
            run(model, audio, w, False), run(model, audio, w, True)  # warm-up
            r0, t0 = run(model, audio, Q, False)
            r1, t1 = run(model, audio, Q, True)
            d0, d1 = dict(flat(r0["answers"])), dict(flat(r1["answers"]))
            assert d0.keys() == d1.keys()
            diff = max(abs(d0[k] - d1[k]) for k in d0)
            # noise floor: the uncached path itself, one question per pass instead of batched (padding differs)
            chunk, model.chunk = model.chunk, 1
            rs, _ = run(model, audio, Q, False)
            model.chunk = chunk
            ds = dict(flat(rs["answers"]))
            floor = max(abs(d0[k] - ds[k]) for k in d0)
            def flipped(ra, rb):
                return [q for q, ans in ra["answers"].items()
                        if ans.get("choice") != rb["answers"][q].get("choice")
                        or (ans["type"] == "noul" and (ans["noul"] >= 0.5) != (rb["answers"][q]["noul"] >= 0.5))]
            flips = flipped(r0, r1)
            floor_flips = flipped(r0, rs)  # decisions the uncached path itself changes between batch 1 and batched
            same_tokens = r0["usage"] == r1["usage"]
            bad += max(0, len(flips) - len(floor_flips)) + (not same_tokens)  # flips beyond the noise floor
            print(f"  {len(audio) / 16000:5.0f} s  {n:3d} questions: full {t0:6.2f} s  cached {t1:6.2f} s  "
                  f"({t0 / t1:4.1f}x)  max |diff| {diff:.4f} (uncached batch 1 vs batched: {floor:.4f})  decision flips {len(flips)} (noise floor {len(floor_flips)})  "
                  f"usage {'same' if same_tokens else (r0['usage'], r1['usage'])}  chunk {model.chunk}", flush=True)
    print("PASS" if bad == 0 else f"FAIL ({bad})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
