# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Choice questions answered through the language-model head: the model picks an option letter. Options are
labelled A, B, C, ...; the prediction is the letter with the highest next-token logit at the start of the answer
(one forward pass, constrained to the option letters).

Two uses in the paper:
  zero-shot baseline   the untouched base model (--backbone)
  "LM head" table      a fine-tuned model (--model: a training run, an export or a Hub id), whose backbone answers
                       through its original, untouched LM head (does fine-tuning make the backbone forget?)

    python scripts/zeroshot.py --backbone qwen2-audio --manifest $OPTIO_DATA/mmau/test.jsonl --out mmau_zs.jsonl
    python scripts/zeroshot.py --model $OPTIO_RUNS/qwen2-audio/optio_improved_rlcd --manifest ... --out mmau_lm.jsonl
"""
import argparse
import json
import string
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optio.backbone import BACKBONES  # noqa: E402
from optio.data.manifest import read_manifest  # noqa: E402
from optio.dataset import load_audio  # noqa: E402
from optio.metrics import choice_metrics  # noqa: E402

LETTERS = string.ascii_uppercase


def prompt(question, cands):
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(cands))
    return f"{question}\nOptions:\n{opts}\nAnswer with the letter of the correct option only."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="qwen2-audio", choices=sorted(BACKBONES))
    ap.add_argument("--model-id", help="default: the backbone's public model")
    ap.add_argument("--model", help="a fine-tuned model (training run, export or Hub id) instead of a base model")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()
    if a.model:
        from optio.model import load_model
        bb = load_model(a.model)[0]  # fine-tuned backbone (LoRA / full weights applied); its LM head is untouched
    else:
        bb = BACKBONES[a.backbone](a.model_id).to("cuda").eval()
    W = bb._unembed.to("cuda")  # the LM head: logits = W h at the answer position
    rows = [r for r in read_manifest(a.manifest, a.limit) if r["primitive"] == "choice"]
    assert max(len(r["candidates"]) for r in rows) <= len(LETTERS)
    letter_ids = [bb.processor.tokenizer.encode(c, add_special_tokens=False)[0] for c in LETTERS]
    out = []

    def load(r):
        return {"audio": [load_audio(p) for p in r["audio"]], "text": prompt(r["question"], r["candidates"]), "row": r}

    for exs in DataLoader(rows, batch_size=a.batch_size, collate_fn=lambda x: [load(r) for r in x], num_workers=4):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = bb(bb.collate(exs).to("cuda"))
        sel = (h.to(W.dtype) @ W[letter_ids].T).float()
        for b, e in enumerate(exs):
            r = e["row"]
            sel[b, len(r["candidates"]):] = float("-inf")
            gold = r["target"] if isinstance(r["target"], int) else int(torch.tensor(r["target"]).argmax())
            out.append({"id": r["id"], "pred": int(sel[b].argmax()), "gold": gold,
                        "letter_probs": torch.softmax(sel[b, :len(r["candidates"])], 0).tolist()})
    with open(a.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    m = choice_metrics([r["pred"] for r in out], [r["gold"] for r in out])
    m["n"] = len(out)
    print(json.dumps(m))


if __name__ == "__main__":
    main()
