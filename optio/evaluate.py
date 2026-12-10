# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Batched inference on a manifest, per-question predictions and metrics.

    optio-eval MODEL --manifest test.jsonl --out predictions.jsonl [protocol options]
    optio-eval --merge shard0.jsonl shard1.jsonl ... --out metrics.json

MODEL is a Hub id, an export folder or a training run folder. Temperatures fitted by optio-calibrate are applied
(--no-temperature: not applied). Protocol options re-ask Choice questions with
other options (the stress tests of the paper, see optio/stress.py): --n-total with --distractors, --keep-own,
--exclude, --only, --paraphrase, --duplicate. --shard / --num-shards evaluate every num_shards-th question.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .dataset import DecisionDataset, collate_targets
from .metrics import choice_metrics, noul_metrics, score_metrics
from .readouts import PRIMITIVES, apply_temperature, masked_log_softmax


@torch.no_grad()
def predict(bb, head, manifest, prompt, batch_size=8, limit=None, shard=0, num_shards=1, num_workers=4,
            temperature=None, keep_logits=False, **proto):
    """Per-question prediction rows. temperature: {type: T} from optio-calibrate (None: uncalibrated).
    keep_logits: also store the log-probabilities ("logp"; yes/no: the logit, "logit"), for optio-calibrate."""
    ds = DecisionDataset(manifest, prompt=prompt, permute=False, limit=limit, **proto)
    sub = Subset(ds, list(range(shard, len(ds), num_shards)))
    dl = DataLoader(sub, batch_size=batch_size, collate_fn=lambda x: x, num_workers=num_workers)
    bb.eval(); head.eval()
    dev = next(head.parameters()).device
    fixed = head.trained_rows() is not None  # Jev head: 64 Choice rows; Optio has no limit
    rows = []
    for exs in dl:
        # more options than the Jev head's rows cannot be represented: counted as errors
        over = [e for e in exs if fixed and isinstance(e.get("order"), dict) and e["order"].get("overflow")]
        rows += [{"id": e["id"], "primitive": "choice", "pred": -1, "gold": e["order"]["gold"], "n": e["n"],
                  "overflow": True} for e in over]
        skip = {id(e) for e in over}
        exs = [e for e in exs if id(e) not in skip]
        if not exs:
            continue
        tgt = collate_targets(exs)
        inputs = bb.collate(exs).to(dev)
        n = tgt["n"].to(dev)
        o = apply_temperature(head.readout(bb, inputs, n, tgt["prim"]), temperature)
        lc = masked_log_softmax(o["choice"], n)[0].cpu()
        zn = o["noul"].float().cpu()
        ls = masked_log_softmax(o["score"], n)[0].cpu()
        pc, pn, ps = lc.exp(), torch.sigmoid(zn), ls.exp()
        for b, e in enumerate(exs):
            prim = PRIMITIVES[e["prim"]]
            r = {"id": e["id"], "primitive": prim}
            if prim == "choice":
                p = pc[b, : e["n"]].numpy()
                r.update(probs=p.tolist(), pred=int(p.argmax()), gold=int(e["t_choice"].argmax()), n=e["n"],
                         options=e["cands"])
                if keep_logits:
                    r["logp"] = lc[b, : e["n"]].tolist()
                for k in ("gold_alt", "dup_src", "dup_pos"):
                    if isinstance(e.get("order"), dict) and k in e["order"]:
                        r[k] = e["order"][k]
            elif prim == "noul":
                r.update(p_true=float(pn[b]), gold=float(e["t_noul"]))
                if keep_logits:
                    r["logit"] = float(zn[b])
            else:
                k = e["n"]
                p = ps[b, :k].numpy()
                if keep_logits:
                    r["logp"] = ls[b, :k].tolist()
                s_norm = float((p * np.arange(k)).sum() / (k - 1))   # expected level, normalized to [0, 1]
                a, bnd = e["score_range"]
                r.update(probs=p.tolist(), pred=a + (bnd - a) * s_norm, gold=a + (bnd - a) * e["s_norm"],
                         range=[a, bnd])
            rows.append(r)
    return rows


def metrics_from_rows(rows):
    """Metrics of a prediction file. A manifest with one question type gives that type's metrics; a manifest
    mixing types gives {type: metrics} plus "mean", the mean of their main metrics (used for selection)."""
    by = {}
    for r in rows:
        by.setdefault(r["primitive"], []).append(r)
    if len(by) == 1:
        return _type_metrics(rows)
    m = {p: {**_type_metrics(rs), "n": len(rs)} for p, rs in by.items()}
    m["mean"] = float(np.mean([main_metric(v) for v in m.values()]))
    return m


def _type_metrics(rows):
    prim = rows[0]["primitive"]
    if prim == "choice":
        m = choice_metrics([r["pred"] for r in rows], [r["gold"] for r in rows])
        if not any(r.get("overflow") for r in rows):
            m.update({k: v for k, v in choice_metrics([r["pred"] for r in rows], [r["gold"] for r in rows],
                                                      [r["probs"] for r in rows]).items() if k != "acc"})
        return m
    if prim == "noul":
        return noul_metrics([r["p_true"] for r in rows], [r["gold"] >= 0.5 for r in rows])
    a, b = rows[0]["range"]
    return score_metrics([r["pred"] for r in rows], [r["gold"] for r in rows], a, b)


def main_metric(m):
    """Higher-is-better summary used for checkpoint selection: accuracy (Choice, yes/no), 100 x Pearson (Score)."""
    if "mean" in m:  # a manifest mixing question types
        return m["mean"]
    return m["pearson"] * 100 if "pearson" in m else m["acc"]


def write_rows(rows, path):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def run_eval(bb, head, manifest, pred_path, prompt, batch_size=8, limit=None, **kw):
    rows = predict(bb, head, manifest, prompt, batch_size, limit, **kw)
    write_rows(rows, pred_path)
    m = metrics_from_rows(rows)
    m["n"] = len(rows)
    return m


def protocol_args(ap):
    ap.add_argument("--n-total", type=int, help="Choice: options per question (gold + others)")
    ap.add_argument("--distractors", help="Choice: text file with extra option texts, one per line")
    ap.add_argument("--keep-own", action="store_true",
                    help="Choice: with --n-total >= the question's own option count, keep all own options and draw "
                         "only the rest from --distractors")
    ap.add_argument("--only", nargs="*", help="Choice: evaluate only questions whose answer is one of these")
    ap.add_argument("--exclude", nargs="*", help="Choice: remove these option texts")
    ap.add_argument("--paraphrase", help="Choice: JSON with 'questions' / 'candidates' paraphrase maps")
    ap.add_argument("--paraphrase-parts", default="questions,candidates", help="maps of --paraphrase to apply")
    ap.add_argument("--duplicate", choices=["gold", "other"], help="Choice: add one duplicate option")


def protocol_from_args(a):
    proto = dict(n_total=a.n_total, only=a.only, exclude=a.exclude, duplicate=a.duplicate, keep_own=a.keep_own,
                 distractors=[line.strip() for line in open(a.distractors) if line.strip()] if a.distractors else None)
    if a.paraphrase:
        para, parts = json.load(open(a.paraphrase)), a.paraphrase_parts.split(",")
        proto.update(para_q=para["questions"] if "questions" in parts else None,
                     para_c=para["candidates"] if "candidates" in parts else None)
    return proto


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate a decision model on a manifest.")
    ap.add_argument("model", nargs="?", help="Hub id, export folder or training run folder")
    ap.add_argument("--manifest")
    ap.add_argument("--out", required=True, help="predictions (.jsonl); with --merge: metrics (.json)")
    ap.add_argument("--weights", default="best_weights.pt", help="weights file of a training run")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--quantize", choices=["fp8"], help="FP8 weights for the language model (GPU of compute "
                    "capability 8.9+)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge", nargs="*", help="merge prediction files into metrics")
    ap.add_argument("--no-temperature", action="store_true",
                    help="ignore the model's temperatures (optio-calibrate): uncalibrated probabilities")
    protocol_args(ap)
    a = ap.parse_args(argv)
    if a.merge:
        rows = [json.loads(line) for p in a.merge for line in open(p)]
        m = metrics_from_rows(rows); m["n"] = len(rows)
        Path(a.out).write_text(json.dumps(m, indent=1)); print(m)
        return
    if not (a.model and a.manifest):
        ap.error("MODEL and --manifest are required")
    from .model import load_model, prompt_cfg
    bb, head, cfg = load_model(a.model, weights=a.weights, quantize=a.quantize)
    temperature = None if a.no_temperature else cfg.get("temperature")
    if temperature:
        print(f"temperatures {temperature}", flush=True)
    rows = predict(bb, head, a.manifest, prompt_cfg(cfg), a.batch_size, a.limit, a.shard, a.num_shards,
                   temperature=temperature, **protocol_from_args(a))
    write_rows(rows, a.out)
    m = metrics_from_rows(rows); m["n"] = len(rows)
    print(json.dumps(m))


if __name__ == "__main__":
    main()
