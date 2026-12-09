# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Rebuild data/offq_pool.json: for each training Choice set, the labels of the OTHER Choice sets (off-question
distractors of the improved recipe), minus its own labels and minus the pairings the question-following probe
tests (MELD never gets the speaker-gender labels or "a human voice"; Common Voice gender never gets the emotions).

    python scripts/make_offq_pool.py [--data $OPTIO_DATA]
"""
import argparse
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.environ.get("OPTIO_DATA"))
a = ap.parse_args()
SETS = ["cochlscene", "nsynth", "nonspeech7k", "meld", "cvgender"]
labels = {d: json.loads(open(f"{a.data}/{d}/test.jsonl").readline())["candidates"] for d in SETS}
held = {"meld": set(labels["cvgender"]) | {"a human voice"}, "cvgender": set(labels["meld"])}
pool = {d: [c for o in SETS if o != d for c in labels[o] if c not in labels[d] and c not in held.get(d, ())]
        for d in SETS}
json.dump(pool, open("data/offq_pool.json", "w"), indent=1)
for d, v in pool.items():
    print(d, len(v))
