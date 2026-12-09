# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Open-ended generation check: does the fine-tuned backbone still write? Greedy free text through the model's own
(untouched) LM head, scored against references.

    python scripts/generation_eval.py manifests --librispeech DIR --clotho DIR --out $OPTIO_DATA/gen
    python scripts/generation_eval.py run MODEL --manifest $OPTIO_DATA/gen/librispeech_test_clean.jsonl --out o.jsonl
    python scripts/generation_eval.py run --base qwen2-audio --manifest ... --out base.jsonl
    python scripts/generation_eval.py score o.jsonl [...]

Manifests: LibriSpeech test-clean (ASR, CC BY 4.0; DIR contains LibriSpeech/test-clean) and the Clotho v2.1
evaluation split (captioning; DIR contains clotho_captions_evaluation.csv and evaluation/). One fixed prompt per
task, the same for every model. Scores: ASR WER (%) after lowercasing and removing punctuation (a reply that wraps
the transcription in quotes after a colon is reduced to the quoted part, for every model); captioning CIDEr and
BLEU-4 (pycocoevalcap) against the 5 references.
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ASR_PROMPT = "Transcribe the speech in this audio. Reply with the transcription only."
CAP_PROMPT = "Describe this audio in one sentence."
NORM = re.compile(r"[^a-z0-9' ]+")


def manifests(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for tr in sorted(Path(a.librispeech, "LibriSpeech/test-clean").glob("*/*/*.trans.txt")):
        for line in tr.read_text().splitlines():
            uid, text = line.split(" ", 1)
            rows.append({"id": uid, "task": "asr", "audio": [str(tr.parent / f"{uid}.flac")], "prompt": ASR_PROMPT,
                         "refs": [text]})
    (out / "librispeech_test_clean.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "asr")
    rows = []
    with open(Path(a.clotho, "clotho_captions_evaluation.csv"), newline="") as f:
        for r in csv.DictReader(f):
            rows.append({"id": r["file_name"], "task": "caption", "audio": [str(Path(a.clotho, "evaluation", r["file_name"]))],
                         "prompt": CAP_PROMPT, "refs": [r[f"caption_{i}"] for i in range(1, 6)]})
    (out / "clotho_eval.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "caption")


def run(a):
    import torch

    from optio.api import _audio_list, generate_batch
    from optio.backbone import BACKBONES
    from optio.model import load_model
    bb = load_model(a.model)[0] if a.model else BACKBONES[a.base]().to("cuda").eval()
    rows = [json.loads(line) for line in open(a.manifest)][: a.limit]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in open(out)} if out.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} rows, {len(done)} done, {len(todo)} to go", flush=True)
    t0 = time.time()
    with open(out, "a") as f:
        for i in range(0, len(todo), a.batch_size):
            part = todo[i:i + a.batch_size]
            exs = [{"audio": _audio_list(r["audio"]), "text": r["prompt"]} for r in part]
            try:
                res = generate_batch(bb, exs, a.max_new_tokens, "cuda")
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                res = [generate_batch(bb, [e], a.max_new_tokens, "cuda")[0] for e in exs]
            for r, (text, _, n) in zip(part, res):
                f.write(json.dumps({"id": r["id"], "task": r["task"], "pred": text, "refs": r["refs"], "n_out": n}) + "\n")
            f.flush()
            if (i // a.batch_size) % 20 == 0:
                print(f"{i + len(part)}/{len(todo)} {time.time() - t0:.0f}s", flush=True)


def norm(s):
    return " ".join(NORM.sub(" ", s.lower().replace("\u2019", "'")).split())


def asr_text(pred):
    m = re.search(r":\s*[\"'\u201c\u2018](.+)[\"'\u201d\u2019]\s*\.?\s*$", pred, re.S)
    return m.group(1) if m else pred


def score(path):
    rows = [json.loads(line) for line in open(path)]
    if rows[0]["task"] == "asr":
        import jiwer
        return {"task": "asr", "n": len(rows), "wer": 100 * jiwer.wer([norm(r["refs"][0]) for r in rows],
                                                                     [norm(asr_text(r["pred"])) for r in rows])}
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    gts = {i: [norm(x) for x in r["refs"]] for i, r in enumerate(rows)}
    res = {i: [norm(r["pred"]) or "empty"] for i, r in enumerate(rows)}
    cider, _ = Cider().compute_score(gts, res)
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    return {"task": "caption", "n": len(rows), "cider": 100 * float(cider), "bleu4": 100 * bleu[3],
            "words": sum(len(v[0].split()) for v in res.values()) / len(rows)}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifests"); m.add_argument("--librispeech", required=True); m.add_argument("--clotho", required=True)
    m.add_argument("--out", required=True)
    r = sub.add_parser("run"); r.add_argument("model", nargs="?"); r.add_argument("--base", choices=["qwen2-audio", "qwen3-omni"])
    r.add_argument("--manifest", required=True); r.add_argument("--out", required=True)
    r.add_argument("--batch-size", type=int, default=8); r.add_argument("--max-new-tokens", type=int, default=128)
    r.add_argument("--limit", type=int)
    s = sub.add_parser("score"); s.add_argument("files", nargs="+")
    a = ap.parse_args()
    if a.cmd == "manifests":
        manifests(a)
    elif a.cmd == "run":
        if bool(a.model) == bool(a.base):
            ap.error("give MODEL or --base")
        run(a)
    else:
        for p in a.files:
            print(p, json.dumps(score(p)))


if __name__ == "__main__":
    main()
