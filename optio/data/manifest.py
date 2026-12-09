# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""The manifest format: one JSON object per line, one decision question per line.

  id          unique example id
  primitive   "choice" | "noul" (yes/no) | "score" (rating)
  audio       list of audio file paths (most questions have one clip; e.g. speaker verification has two).
              Relative paths are resolved against the manifest's folder. Any format soundfile reads;
              16 kHz mono is expected for training (optio-prepare writes 16 kHz mono FLAC).
  question    the question about the audio
  choice:     candidates   list of option texts
              target       index of the correct option (or a list of probabilities: soft target)
  noul:       target       1.0 = yes, 0.0 = no (values in between: soft target, e.g. annotator agreement)
              true_meaning optional, what "yes" means (e.g. "the speaker is sarcastic")
  score:      levels       number of rating levels K (2..10)
              score_range  [lo, hi], the scale of target (e.g. [1, 5] for MOS)
              target       the rating on that scale (continuous values are fine)
              criteria     optional level labels "0 = bad, 1 = poor, ..., 4 = excellent" (unlabelled levels keep
                           their number)
  dataset     optional dataset name (used to pick off-question distractors during training)
  max_s       optional crop length in seconds (default and maximum: 30 s)
Any other field is kept and ignored.
"""
import json
from pathlib import Path


def write_manifest(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_manifest(path, limit=None):
    base = Path(path).resolve().parent
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if isinstance(r.get("audio"), str):
                    r["audio"] = [r["audio"]]
                if isinstance(r.get("audio"), list):
                    r["audio"] = [a if Path(a).is_absolute() else str(base / a) for a in r["audio"]]
                rows.append(r)
                if limit and len(rows) >= limit:
                    break
    return rows


def resample_to_flac(src, dst, target_sr=16000):
    """Load any audio file, downmix to mono, resample, save 16-bit FLAC (skipped if dst exists)."""
    from math import gcd

    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    dst = Path(dst)
    if dst.exists():
        return str(dst)
    x, sr = sf.read(src, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != target_sr:
        g = gcd(sr, target_sr)
        x = resample_poly(x, target_sr // g, sr // g).astype(np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.flac")
    sf.write(tmp, np.clip(x, -1, 1), target_sr, subtype="PCM_16")
    tmp.rename(dst)
    return str(dst)


def check_row(r):
    """Raise ValueError if a manifest row is malformed (used by optio-check-manifest and the training loader)."""
    def need(*keys):
        for k in keys:
            if k not in r:
                raise ValueError(f"{r.get('id', '?')}: missing field {k!r}")
    need("id", "primitive", "audio", "question", "target")
    p = r["primitive"]
    if p == "choice":
        need("candidates")
        n = len(r["candidates"])
        if n < 2:
            raise ValueError(f"{r['id']}: a choice question needs at least 2 candidates")
        t = r["target"]
        if isinstance(t, list):
            if len(t) != n or abs(sum(t) - 1) > 1e-3:
                raise ValueError(f"{r['id']}: soft target must be {n} probabilities summing to 1")
        elif not (isinstance(t, int) and 0 <= t < n):
            raise ValueError(f"{r['id']}: target must be an option index in 0..{n - 1}")
    elif p == "noul":
        if not 0.0 <= float(r["target"]) <= 1.0:
            raise ValueError(f"{r['id']}: yes/no target must be in [0, 1]")
    elif p == "score":
        need("levels", "score_range")
        if not 2 <= int(r["levels"]) <= 10:
            raise ValueError(f"{r['id']}: levels must be 2..10")
        lo, hi = r["score_range"]
        if not lo <= float(r["target"]) <= hi:
            raise ValueError(f"{r['id']}: target {r['target']} outside score_range {r['score_range']}")
    else:
        raise ValueError(f"{r.get('id', '?')}: unknown primitive {p!r} (choice, noul, score)")
