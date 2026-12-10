# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""The paper's stress tests, with the model loaded once:

    optio-stress MODEL TEST [--data $OPTIO_DATA] [--out DIR]

TEST:
  option-counts  every Choice test set re-asked with n options: the gold + others drawn from the set's own labels
                 and the pooled labels of all training Choice sets (data/choice_label_pool.txt), shuffled;
                 n = K (own labels only: the control), 4, 13, 20, 30, 40. Labels that are true of every clip of a
                 set (data/choice_pool_exclude.json) are removed for that set. About 1,000 questions per set.
  many-options   ESC-50 with all 50 labels + (n - 50) AudioSet class names that describe no ESC-50 sound
                 (data/esc50_audioset_distractors.txt), n = 50, 64, 100, 150, 200, 219; 1,000 clips. The Jev head
                 runs n <= 64 only.
  robustness     same questions as the option-count control, with option texts / questions paraphrased
                 (data/robustness_paraphrases.json) or one duplicated option (the gold or a wrong one).
  probe          question following: MELD emotion questions with 3 extra options that are true of every clip
                 (speaker gender, "a human voice") or false; Common Voice gender questions with the 7 emotions.
  score-levels   NISQA overall and VoiceMOS re-asked with K = 5 (control), 3, 7, 10 levels.
Prediction files go to OUT/<test>/ (default: MODEL/stress if MODEL is a local folder); existing files are kept,
so an interrupted run resumes. A summary is printed at the end.
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from .evaluate import metrics_from_rows, predict, write_rows

DATA_FILES = Path(__file__).resolve().parents[1] / "data"
CHOICE_SETS = ["cochlscene", "nsynth", "nonspeech7k", "meld"]
TESTS = ("option-counts", "many-options", "robustness", "probe", "score-levels")


def lines(p):
    return [x.strip() for x in open(p) if x.strip()]


def first_row(man):
    return json.loads(open(man).readline())


class Runner:
    def __init__(self, bb, head, prompt, out, batch_size=8):
        self.bb, self.head, self.prompt, self.out, self.bs = bb, head, prompt, Path(out), batch_size

    def run(self, name, manifest, **kw):
        """Predictions for one variant (cached in OUT/name.jsonl); returns the rows."""
        f = self.out / f"{name}.jsonl"
        if f.exists() and f.stat().st_size:
            return [json.loads(x) for x in open(f)]
        f.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{name}]", flush=True)
        rows = predict(self.bb, self.head, manifest, self.prompt, kw.pop("batch_size", self.bs), **kw)
        write_rows(rows, f.with_suffix(".tmp"))
        f.with_suffix(".tmp").rename(f)
        return rows


def acc(rows):
    return 100.0 * np.mean([r["pred"] == r["gold"] or r["pred"] == r.get("gold_alt", -2) for r in rows])


def shards(man):
    return max(1, math.ceil(sum(1 for _ in open(man)) / 1000))


def option_counts(R, data):
    pool, excl = DATA_FILES / "choice_label_pool.txt", json.load(open(DATA_FILES / "choice_pool_exclude.json"))
    res = {}
    for ds in CHOICE_SETS:
        man = f"{data}/{ds}/test.jsonl"
        own = first_row(man)["candidates"]
        K, ex = len(own), excl.get(ds, [])
        M = len([c for c in dict.fromkeys(own + lines(pool)) if c not in set(ex)])
        for n in dict.fromkeys(min(x, M) for x in (K, 4, 13, 20, 30, 40)):
            kw = dict(n_total=n, shard=0, num_shards=shards(man), exclude=ex or None)
            if n > K:
                kw["distractors"] = lines(pool)
            res[f"{ds} n={n}"] = acc(R.run(f"option-counts/{ds}_n{n}", man, **kw))
    return res


def many_options(R, data):
    man = f"{data}/esc50/test.jsonl"
    ns = (50, 64) if R.head.trained_rows() is not None else (50, 64, 100, 150, 200, 219)
    return {f"esc50 n={n}": acc(R.run(f"many-options/esc50_n{n}", man, n_total=n, keep_own=True, batch_size=4,
                                      distractors=lines(DATA_FILES / "esc50_audioset_distractors.txt"),
                                      shard=0, num_shards=2)) for n in ns}


def robustness(R, data):
    para = json.load(open(DATA_FILES / "robustness_paraphrases.json"))
    res = {}
    for ds in CHOICE_SETS:
        man = f"{data}/{ds}/test.jsonl"
        K = len(first_row(man)["candidates"])
        base = dict(n_total=K, shard=0, num_shards=shards(man))
        ctrl = R.run(f"option-counts/{ds}_n{K}", man, **base)
        res[f"{ds} control"] = acc(ctrl)
        variants = {"para_c": dict(para_c=para["candidates"]), "para_q": dict(para_q=para["questions"]),
                    "para_qc": dict(para_c=para["candidates"], para_q=para["questions"]),
                    "dup_gold": dict(duplicate="gold"), "dup_other": dict(duplicate="other")}
        for v, kw in variants.items():
            rows = R.run(f"robustness/{ds}_{v}", man, **base, **kw)
            if v.startswith("para"):  # same options in the same order: how often does the chosen option change?
                changed = 100 * np.mean([x["pred"] != y["pred"] for x, y in zip(ctrl, rows)])
                res[f"{ds} {v}"] = f"acc {acc(rows):.1f}, answer changed {changed:.1f} %"
            else:
                res[f"{ds} {v}"] = acc(rows)
    return res


def probe(R, data):
    spec = [("meld_ctrl", "meld", 7, None), ("meld_true", "meld", 10, "probe_true_offq.txt"),
            ("meld_false", "meld", 10, "probe_false_offq.txt"), ("cvgender_ctrl", "cvgender", 2, None),
            ("cvgender_emo", "cvgender", 9, "probe_emotions.txt"), ("cvgender_false", "cvgender", 5, "probe_false_offq.txt")]
    res = {}
    for name, ds, n, dis in spec:
        man = f"{data}/{ds}/test.jsonl"
        kw = dict(n_total=n, shard=0, num_shards=shards(man))
        if dis:
            kw["distractors"] = lines(DATA_FILES / dis)
        res[name] = acc(R.run(f"probe/{name}", man, **kw))
    return res


def score_levels(R, data):
    import re
    res = {}
    for ds, man in (("nisqa_overall", f"{data}/nisqa/overall/test.jsonl"), ("voicemos", f"{data}/bvcc/test.jsonl")):
        for k in (5, 3, 7, 10):
            m = R.out / f"score-levels/{ds}_k{k}.manifest.jsonl"
            m.parent.mkdir(parents=True, exist_ok=True)
            with open(man) as f, open(m, "w") as g:  # same audio, question, targets; K levels, end labels kept
                for line in f:
                    r = json.loads(line)
                    parts = [p.strip() for p in r["criteria"].split(",")]
                    lo, hi = (re.sub(r"^\d+\s*=\s*", "", parts[0]), re.sub(r"^\d+\s*=\s*", "", parts[-1]))
                    r.update(levels=k, criteria=f"0 = {lo}, {k - 1} = {hi}")
                    g.write(json.dumps(r) + "\n")
            mt = metrics_from_rows(R.run(f"score-levels/{ds}_k{k}", str(m)))
            res[f"{ds} K={k}"] = f"pearson {mt['pearson']:.3f}"
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the paper's stress tests on a model.")
    ap.add_argument("model", help="Hub id, export folder or training run folder")
    ap.add_argument("tests", nargs="+", choices=TESTS + ("all",))
    ap.add_argument("--data", default=os.environ.get("OPTIO_DATA"), help="data root (default: $OPTIO_DATA)")
    ap.add_argument("--out", help="output folder (default: MODEL/stress)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--quantize", choices=["fp8"], help="FP8 weights for the language model (GPU of compute "
                    "capability 8.9+)")
    a = ap.parse_args(argv)
    if not a.data:
        ap.error("--data or OPTIO_DATA is required")
    out = a.out or (str(Path(a.model) / "stress") if Path(a.model).exists() else None)
    if not out:
        ap.error("--out is required for a Hub model")
    from .model import load_model, prompt_cfg
    bb, head, cfg = load_model(a.model, quantize=a.quantize)
    R = Runner(bb, head, prompt_cfg(cfg), out, a.batch_size)
    fns = {"option-counts": option_counts, "many-options": many_options, "robustness": robustness, "probe": probe,
           "score-levels": score_levels}
    summary = {}
    for t in (TESTS if "all" in a.tests else a.tests):
        summary[t] = fns[t](R, a.data)
        for k, v in summary[t].items():
            print(f"{t:14s} {k:28s} {v:.1f}" if isinstance(v, float) else f"{t:14s} {k:28s} {v}", flush=True)
    Path(out, "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
