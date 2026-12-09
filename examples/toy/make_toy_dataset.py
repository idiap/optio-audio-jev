# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""A tiny synthetic dataset in the manifest format (optio/data/manifest.py), to try training end to end in minutes:
"what kind of tone is this?" (Choice, 4 pitch bands), "is the tone pure?" (yes/no) and "how loud is it?" (Score).

    python examples/toy/make_toy_dataset.py examples/toy     # writes audio/ and {train,val,test}.jsonl
    optio-train --config examples/toy/finetune_toy.yaml
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
bands = [(100, 200), (300, 500), (800, 1300), (2000, 3500)]
names = ["a very low pitch tone", "a low-mid pitch tone", "a high-mid pitch tone", "a very high pitch tone"]
rng = np.random.default_rng(0)
for split, n in [("train", 400), ("val", 60), ("test", 60)]:
    rows = []
    for i in range(n):
        band, noisy, loud = int(rng.integers(4)), bool(rng.integers(2)), int(rng.integers(5))
        t = np.arange(int(16000 * rng.uniform(1.0, 3.0))) / 16000
        x = np.sin(2 * np.pi * rng.uniform(*bands[band]) * t) + (0.5 if noisy else 0.01) * rng.standard_normal(t.size)
        x = (0.05 + 0.15 * loud) * x / np.abs(x).max()
        rel = f"audio/{split}/{i}.flac"   # relative paths resolve against the manifest's folder
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        sf.write(out / rel, x.astype(np.float32), 16000)
        base = {"dataset": "toy", "audio": [rel]}
        rows += [
            {**base, "id": f"{split}{i}_pitch", "primitive": "choice", "question": "What kind of tone is this?",
             "candidates": names, "target": band},
            {**base, "id": f"{split}{i}_noise", "primitive": "noul", "question": "Is there background noise?",
             "true_meaning": "the tone has audible background noise", "target": float(noisy)},
            {**base, "id": f"{split}{i}_loud", "primitive": "score", "question": "How loud is this recording?",
             "levels": 5, "score_range": [1, 5], "target": float(loud + 1),
             "criteria": "0 = very quiet, 1 = quiet, 2 = moderate, 3 = loud, 4 = very loud"},
        ]
    with open(out / f"{split}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
print("wrote", out)
