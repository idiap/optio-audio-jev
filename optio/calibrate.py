# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Temperature calibration of a fine-tuned model (post-hoc temperature scaling, Guo et al., 2017).

    optio-calibrate MODEL --manifest val.jsonl [--manifest more_val.jsonl ...] [--batch-size 8] [--limit N]
                    [--dry-run]

Fits one temperature T per decision type (choice, noul = yes/no, score) on validation questions, by minimizing the
negative log-likelihood (NLL) of the correct answers. Every logit of that type is then divided by T: T > 1 softens
over-confident probabilities, T < 1 sharpens under-confident ones. The answers never change (the most likely
option and the yes/no side stay the same); only the probabilities and the confidences do.

MODEL is a local training run folder (writes <run>/temperature.json, which optio-export copies into the export)
or a local export folder (writes "temperature" into readout_config.json). Every loader applies it: OptioModel,
optio-eval, optio-serve and transformers' pipeline("decision"). Fitting always starts from the uncalibrated model,
so running it again replaces the old temperatures. Types without validation questions are not written (T = 1).
A type whose fit runs into the edge of the search range [T_MIN, T_MAX] is not written either: at T_MIN the
validation answers are all right and separated (no finite temperature is best, the fit only makes the probabilities
more extreme); at T_MAX they carry no information. Such a type stays uncalibrated, and the reason is printed.

When to use it: after fine-tuning on one task, with a validation set of that task (a few hundred questions per
type are enough). The released models were calibrated with RLCD on a mixture of tasks, where one temperature per
type does not transfer across tasks; they ship without one.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .metrics import ece

T_MIN, T_MAX = 0.05, 20.0


def _logsumexp(x):
    m = np.max(x)
    return m + np.log(np.exp(x - m).sum())


def _softplus(x):
    return np.logaddexp(0.0, x)


def score_soft_target(s_norm, k):
    """Two-hot target over k levels (the training target, optio.losses.score_target)."""
    pos = min(max(s_norm, 0.0), 1.0) * (k - 1)
    lo = int(np.floor(pos)); hi = min(lo + 1, k - 1); w = pos - lo
    t = np.zeros(k)
    t[lo] += 1 - w; t[hi] += w
    return t


def nll(rows, kind, T):
    """Mean NLL of the gold answers for rows of one decision type, with logits divided by T. Rows come from
    optio.evaluate.predict(..., keep_logits=True)."""
    if kind == "noul":
        z = np.array([r["logit"] for r in rows]) / T
        y = np.array([r["gold"] for r in rows], dtype=float)
        return float(np.mean(y * _softplus(-z) + (1 - y) * _softplus(z)))
    tot = 0.0
    for r in rows:
        z = np.asarray(r["logp"], dtype=float) / T
        logp = z - _logsumexp(z)
        if kind == "choice":
            tot -= logp[r["gold"]]
        else:
            a, b = r["range"]
            tot -= float((score_soft_target((r["gold"] - a) / (b - a), len(z)) * logp).sum())
    return tot / len(rows)


def fit(rows, kind):
    """Temperature minimizing the NLL (bounded 1-D search on log T)."""
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda lt: nll(rows, kind, float(np.exp(lt))), bounds=(np.log(T_MIN), np.log(T_MAX)),
                          method="bounded", options={"xatol": 1e-4})
    return float(np.exp(res.x))


def top_ece(rows, kind, T):
    """ECE (%) of the answer given, with logits divided by T (choice, noul; None for score)."""
    if kind == "noul":
        p = 1 / (1 + np.exp(-np.array([r["logit"] for r in rows]) / T))
        y = np.array([r["gold"] for r in rows]) >= 0.5
        return 100 * ece(np.maximum(p, 1 - p), (p >= 0.5) == y)
    if kind == "choice":
        conf, ok = [], []
        for r in rows:
            z = np.asarray(r["logp"], dtype=float) / T
            p = np.exp(z - _logsumexp(z))
            conf.append(p.max()); ok.append(int(p.argmax()) == r["gold"])
        return 100 * ece(conf, ok)
    return None


AT_EDGE = {
    "low": "every validation answer is right and confident, so the fit only pushes the probabilities to 0 or 1; "
           "left uncalibrated (use a harder or larger validation set)",
    "high": "the answers carry no information on these questions; left uncalibrated",
}


def calibrate_rows(rows):
    """{type: {"T", "n", "nll_before", "nll_after", "ece_before", "ece_after"}} for the types present in rows.
    T is None (and "skipped" gives the reason) when the fit runs into the edge of [T_MIN, T_MAX]."""
    out = {}
    for kind in ("choice", "noul", "score"):
        sub = [r for r in rows if r["primitive"] == kind and not r.get("overflow")]
        if not sub:
            continue
        T = fit(sub, kind)
        edge = "low" if T < T_MIN * 1.05 else "high" if T > T_MAX / 1.05 else None
        if edge:
            out[kind] = {"T": None, "n": len(sub), "skipped": AT_EDGE[edge]}
            continue
        out[kind] = {"T": round(T, 4), "n": len(sub), "nll_before": nll(sub, kind, 1.0), "nll_after": nll(sub, kind, T),
                     "ece_before": top_ece(sub, kind, 1.0), "ece_after": top_ece(sub, kind, T)}
    return out


def write_temperature(model_dir, temps):
    """Store {type: T} with a local run (temperature.json) or export (readout_config.json["temperature"]);
    empty temps remove the stored temperatures."""
    from .model import is_export
    d = Path(model_dir)
    if is_export(d):
        f = d / "readout_config.json"
        rc = json.loads(f.read_text())
        rc.pop("temperature", None)
        if temps:
            rc["temperature"] = temps
        f.write_text(json.dumps(rc, indent=1) + "\n")
        return f
    if not (d / "config.json").exists():
        raise SystemExit(f"{d}: not a training run or an export folder")
    f = d / "temperature.json"
    if temps:
        f.write_text(json.dumps(temps, indent=1) + "\n")
    else:
        f.unlink(missing_ok=True)
    return f


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fit one temperature per decision type on validation questions.")
    ap.add_argument("model", help="local training run folder or export folder")
    ap.add_argument("--manifest", action="append", required=True, help="validation manifest (repeat for several)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, help="questions per manifest")
    ap.add_argument("--weights", default="best_weights.pt", help="weights file of a training run")
    ap.add_argument("--dry-run", action="store_true", help="print the fit, write nothing")
    a = ap.parse_args(argv)
    if not Path(a.model).is_dir():
        raise SystemExit(f"{a.model}: a local folder is needed (the temperatures are written into it). For a Hub "
                         f"model, download it first: hf download {a.model} --local-dir DIR")
    from .evaluate import predict
    from .model import load_model, prompt_cfg
    bb, head, cfg = load_model(a.model, weights=a.weights)
    rows = []
    for m in a.manifest:
        rows += predict(bb, head, m, prompt_cfg(cfg), a.batch_size, a.limit, keep_logits=True)  # uncalibrated
    res = calibrate_rows(rows)
    if not res:
        raise SystemExit("no validation questions")
    for kind, r in res.items():
        if r["T"] is None:
            print(f"{kind:7s} not calibrated  ({r['n']} questions): {r['skipped']}")
            continue
        e = (f"  ECE {r['ece_before']:.2f} % -> {r['ece_after']:.2f} %" if r["ece_before"] is not None else "")
        print(f"{kind:7s} T = {r['T']:.3f}  ({r['n']} questions)  NLL {r['nll_before']:.4f} -> {r['nll_after']:.4f}{e}")
    if cfg.get("temperature"):
        print(f"replacing the previous temperatures {cfg['temperature']}")
    if a.dry_run:
        return
    temps = {k: r["T"] for k, r in res.items() if r["T"] is not None}
    if not temps and not cfg.get("temperature"):
        print("nothing to write")
        return
    f = write_temperature(a.model, temps)
    if not temps:
        print(f"removed the previous temperatures from {f}")
        return
    print(f"wrote {f}")


if __name__ == "__main__":
    main()
