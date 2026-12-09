# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Client for an Optio server (optio-serve), standard library only. The request format is TypeSafe's System One API
(POST /v1/systemone): questions of type choice / noul (yes-no) / score, audio sent inline as base64.

    optio-serve idiap/Optio-Qwen2-Audio-7B --port 8000          # on the GPU machine
    python examples/api_client.py clip.wav --url http://localhost:8000
"""
import argparse
import base64
import json
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("audio")
ap.add_argument("--url", default="http://localhost:8000")
a = ap.parse_args()

models = json.load(urllib.request.urlopen(f"{a.url}/v1/models"))
name = models["data"][0]["id"]
p = Path(a.audio)
request = {
    "model": name,
    "state": "clip",
    "assets": {"clip": {"type": "audio", "format": p.suffix.lstrip(".") or "wav",
                        "data_base64": base64.b64encode(p.read_bytes()).decode()}},
    "questions": {
        "scene": {"type": "choice", "instructions": "In which acoustic scene was this audio recorded?",
                  "criteria": ["inside a bus", "in a cafe", "in a park", "on a street", "at home", "in an office"]},
        "speech": {"type": "noul", "instructions": "Does the recording contain speech?"},
        "quality": {"type": "score", "instructions": "How would you rate the overall quality of the audio?",
                    "criteria": ["bad", "poor", "fair", "good", "excellent"]},
    },
}
req = urllib.request.Request(f"{a.url}/v1/systemone", data=json.dumps(request).encode(),
                             headers={"Content-Type": "application/json"})
print(json.dumps(json.load(urllib.request.urlopen(req)), indent=1))
