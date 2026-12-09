# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Small command-line tools: optio-export (training run -> publishable folder) and optio-check-manifest."""
import argparse
import sys
from collections import Counter


def export_main(argv=None):
    ap = argparse.ArgumentParser(description="Export a training run in the published (Hugging Face) form.")
    ap.add_argument("run", help="training run folder (config.json + best_weights.pt)")
    ap.add_argument("out", help="output folder")
    ap.add_argument("--name", help="model name (default: Optio-<base model>)")
    ap.add_argument("--weights", default="best_weights.pt")
    a = ap.parse_args(argv)
    from .model import export
    export(a.run, a.out, a.name, a.weights)


def check_manifest_main(argv=None):
    ap = argparse.ArgumentParser(description="Validate manifest files (one decision question per JSON line).")
    ap.add_argument("manifests", nargs="+")
    ap.add_argument("--audio", action="store_true", help="also check that every audio file exists and can be read")
    a = ap.parse_args(argv)
    from pathlib import Path

    from .data.manifest import check_row, read_manifest
    bad = 0
    for m in a.manifests:
        rows = read_manifest(m)
        kinds = Counter(r.get("primitive") for r in rows)
        for r in rows:
            try:
                check_row(r)
                if a.audio:
                    import soundfile as sf
                    for p in r["audio"]:
                        if not Path(p).exists():
                            raise ValueError(f"{r['id']}: missing audio {p}")
                        sf.info(p)
            except (ValueError, RuntimeError) as e:
                bad += 1
                if bad <= 20:
                    print(f"{m}: {e}")
        print(f"{m}: {len(rows)} questions {dict(kinds)}")
    if bad:
        print(f"{bad} invalid rows")
        sys.exit(1)
