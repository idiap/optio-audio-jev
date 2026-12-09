# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Manifest dataset with deterministic, resume-safe randomness.

Every random choice (option order, sampled options, augmentation) is a function of (seed, epoch, index), so a
resumed run sees exactly the same examples as an uninterrupted one.
"""
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from .data.manifest import read_manifest
from .losses import score_target
from .prompts import serialize
from .readouts import MAX_CHOICE, MAX_SCORE, PRIM_ID

MAX_AUDIO_S = 30.0  # Whisper-style encoders take <= 30 s


def load_audio(path, sr=16000, max_s=MAX_AUDIO_S):
    x, fsr = sf.read(path, dtype="float32", always_2d=True, frames=int(min(max_s, MAX_AUDIO_S) * sr))
    assert fsr == sr, f"{path}: expected {sr} Hz, got {fsr}"
    return x.mean(1)


class DecisionDataset(Dataset):
    """Decision questions from a manifest (optio/data/manifest.py), serialized for one prompt style.

    prompt: {"style": "optio" | "jev", "layout": "inline" | "grouped"} (optio/prompts.py)
    permute: shuffle Choice options per example (training); the target follows the permutation.
    Choice-option protocols (stress tests, training augmentation):
      distractors: extra candidate texts to draw from (pooled label sets); with n_total, each
        example gets the gold + others from (own candidates + distractors) up to n_total options
      exclude: candidate texts removed everywhere; examples whose gold is excluded are dropped
      only: keep only examples whose gold is in this set (evaluate held-out classes)
      para_q / para_c: {text: paraphrase} maps applied to the question / the presented candidate
        texts (after selection and order, so the order matches the run without paraphrases)
      duplicate: "gold" | "other": insert one extra copy of the gold / of a random non-gold option
        at a random position (n grows by 1); order["gold_alt"] is the gold's second slot, if any
      offq / offq_p / offq_max: off-question distractors (training, the paper's improved recipe).
        offq = {dataset: [labels]}; with probability offq_p per Choice example (seeded) 1..offq_max labels of
        its dataset's list are added to its own options (all kept), at random positions; the target is
        unchanged (zero on the added ones). The added labels may be TRUE of the clip but never answer the
        question, so the readout has to read the question.
      para_aug / para_aug_p: option-paraphrase augmentation (training, the paper's improved recipe). para_aug =
        {label: [paraphrases]} (data/label_paraphrases.json); with probability para_aug_p per Choice example (seeded),
        every presented option that has paraphrases is replaced by one drawn uniformly from [label] + its
        paraphrases (so the original wording keeps appearing). Applied after offq / duplicates; target unchanged.
    All randomness is a function of (seed, epoch, index), as for the permutation.
    """

    def __init__(self, manifest, prompt=None, permute=False, seed=0, limit=None, distractors=None,
                 n_total=None, exclude=None, only=None, para_q=None, para_c=None, duplicate=None,
                 offq=None, offq_p=0.0, offq_max=4, para_aug=None, para_aug_p=0.0, keep_own=False):
        self.prompt = dict(prompt or {})
        rows = read_manifest(manifest, limit)
        self.exclude, self.only = set(exclude or []), set(only or [])
        if self.exclude or self.only:
            keep = []
            for r in rows:
                if r["primitive"] == "choice":
                    gold = r["candidates"][r["target"]] if isinstance(r["target"], int) else None
                    if gold in self.exclude or (self.only and gold not in self.only):
                        continue
                keep.append(r)
            rows = keep
        self.rows = rows
        self.permute, self.seed, self.epoch = permute, seed, 0
        self.n_total = n_total
        self.distractors = list(distractors or [])
        self.keep_own = bool(keep_own)  # n_total >= own label count: all own labels, then distractors
        self.offq, self.offq_p, self.offq_max = dict(offq or {}), float(offq_p), int(offq_max)
        self.para_q, self.para_c = dict(para_q or {}), dict(para_c or {})
        self.para_aug, self.para_aug_p = dict(para_aug or {}), float(para_aug_p)
        assert duplicate in (None, "gold", "other"), duplicate
        self.duplicate = duplicate

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        ex = {"id": r["id"], "prim": PRIM_ID[r["primitive"]],
              "audio": [load_audio(a, max_s=r.get("max_s", MAX_AUDIO_S)) for a in r["audio"]]}
        if r["primitive"] == "choice":
            cands, t, order = self._choice_candidates(r, i)
            if self.offq_p and self.offq.get(r.get("dataset")):
                cands, t, order = self._add_offq(r, cands, t, order, i)
            if self.duplicate:
                cands, t, order = self._duplicate(cands, t, order, i)
            if self.para_q or self.para_c:
                r = dict(r, question=self.para_q.get(r["question"], r["question"]))
                cands = [self.para_c.get(c, c) for c in cands]
            if self.para_aug_p:
                prng = np.random.default_rng([self.seed, self.epoch, i, 19])
                if prng.random() < self.para_aug_p:
                    cands = [c if not self.para_aug.get(c) else
                             ([c] + self.para_aug[c])[int(prng.integers(0, len(self.para_aug[c]) + 1))] for c in cands]
            ex.update(text=serialize(r, cands, **self.prompt), n=len(cands), t_choice=t, order=order, cands=cands)
        elif r["primitive"] == "noul":
            ex.update(text=serialize(r, **self.prompt), n=2, t_noul=float(r["target"]))
        else:
            k = int(r["levels"])
            assert 2 <= k <= MAX_SCORE
            a, b = r["score_range"]
            s = (float(r["target"]) - a) / (b - a)
            ex.update(text=serialize(r, **self.prompt), n=k, s_norm=s, score_range=(a, b))
        return ex


def _choice_candidates_impl(self, r, i):
    """Returns (candidate texts in presentation order, target vector, order info)."""
    rng = np.random.default_rng([self.seed, self.epoch, i, 7])
    tgt = r["target"]
    base = [c for c in r["candidates"] if c not in self.exclude]
    protocol = self.n_total or self.distractors
    if not protocol:
        n = len(r["candidates"])
        order = np.arange(n)
        if self.permute:
            order = np.random.default_rng([self.seed, self.epoch, i]).permutation(n)
        cands = [r["candidates"][j] for j in order]
        assert n >= 2
        t = np.zeros(max(MAX_CHOICE, n), np.float32)
        if isinstance(tgt, int):
            t[int(np.where(order == tgt)[0][0])] = 1.0
        else:
            t[:n] = np.asarray(tgt, np.float32)[order]
        return cands, t, order.tolist() if n <= MAX_CHOICE else {"gold": int(t.argmax()), "n": n, "overflow": True}
    assert isinstance(tgt, int), "option protocols need hard targets"
    gold = r["candidates"][tgt]
    pool = [c for c in dict.fromkeys(base + self.distractors) if c != gold and c not in self.exclude]
    n = self.n_total or len(base)
    n = min(n, len(pool) + 1)
    own = [c for c in dict.fromkeys(base) if c != gold and c not in self.exclude]
    if self.keep_own and n - 1 >= len(own):  # every own label, distractors only fill the rest
        rest = [c for c in pool if c not in set(own)]
        others = own + [rest[j] for j in rng.choice(len(rest), n - 1 - len(own), replace=False)]
    else:
        others = [pool[j] for j in rng.choice(len(pool), n - 1, replace=False)] if n > 1 else []
    cands = [gold] + others
    perm = rng.permutation(n) if (self.permute or self.n_total or self.distractors) else np.arange(n)
    cands = [cands[j] for j in perm]
    t = np.zeros(max(MAX_CHOICE, n), np.float32)
    t[int(np.where(perm == 0)[0][0])] = 1.0
    info = {"gold": int(np.where(perm == 0)[0][0]), "n": n}
    if n > MAX_CHOICE:  # beyond the Jev head's 64 rows (Optio has no limit)
        info["overflow"] = True
    return cands, t, info


DecisionDataset._choice_candidates = _choice_candidates_impl


def _add_offq_impl(self, r, cands, t, order, i):
    """Off-question distractors (see the class docstring). Returns the input unchanged when not drawn."""
    rng = np.random.default_rng([self.seed, self.epoch, i, 17])
    if t is None or rng.random() >= self.offq_p:
        return cands, t, order
    pool = [c for c in self.offq[r["dataset"]] if c not in cands]
    k = min(int(rng.integers(1, self.offq_max + 1)), len(pool), MAX_CHOICE - len(cands))
    if k <= 0:
        return cands, t, order
    n = len(cands)
    full = cands + [pool[j] for j in rng.choice(len(pool), k, replace=False)]
    tf = np.concatenate([t[:n], np.zeros(k, np.float32)])
    perm = rng.permutation(n + k)
    t2 = np.zeros(MAX_CHOICE, np.float32)
    t2[: n + k] = tf[perm]
    info = {"gold": int(t2.argmax()), "n": n + k, "offq": k}
    return [full[j] for j in perm], t2, info


DecisionDataset._add_offq = _add_offq_impl


def _duplicate_impl(self, cands, t, order, i):
    """Insert one extra copy of the gold (or of a random other option) at a random position."""
    assert t is not None and t.max() == 1.0, "duplicate protocol needs a hard, representable target"
    rng = np.random.default_rng([self.seed, self.epoch, i, 11])
    n = len(cands)
    g = int(t.argmax())
    src = g if self.duplicate == "gold" else int(rng.choice([j for j in range(n) if j != g]))
    pos = int(rng.integers(0, n + 1))           # new copy goes before position pos
    cands = cands[:pos] + [cands[src]] + cands[pos:]
    shift = lambda j: j + (j >= pos)
    g2 = shift(g)
    o = {"gold": g2, "n": n + 1, "dup_src": shift(src), "dup_pos": pos}
    if self.duplicate == "gold":
        o["gold_alt"] = pos
    if n + 1 > MAX_CHOICE:
        o["overflow"] = True
    t2 = np.zeros(max(MAX_CHOICE, n + 1), np.float32)
    t2[g2] = 1.0
    return cands, t2, o


DecisionDataset._duplicate = _duplicate_impl


def collate_targets(exs):
    """Target tensors shared by every backbone; the backbone adds model inputs."""
    B = len(exs)
    prim = torch.tensor([e["prim"] for e in exs])
    n = torch.tensor([e["n"] for e in exs])
    W = max([MAX_CHOICE] + [len(e["t_choice"]) for e in exs if e.get("t_choice") is not None])
    t_choice = torch.zeros(B, W)
    t_noul = torch.zeros(B)
    s_norm = torch.zeros(B)
    for b, e in enumerate(exs):
        if e.get("t_choice") is not None:
            t_choice[b, : len(e["t_choice"])] = torch.from_numpy(e["t_choice"])
        t_noul[b] = e.get("t_noul", 0.0)
        s_norm[b] = e.get("s_norm", 0.0)
    t_score = score_target(s_norm, torch.where(prim == 2, n, torch.full_like(n, 2)), MAX_SCORE)
    return {"prim": prim, "n": n, "t_choice": t_choice, "t_noul": t_noul, "t_score": t_score,
            "s_norm": s_norm, "ids": [e["id"] for e in exs],
            "order": [e.get("order") for e in exs],
            "score_range": [e.get("score_range") for e in exs]}


class MixtureDataset(Dataset):
    """Several manifests trained jointly. specs: list of (path, weight); proto: DecisionDataset arguments.

    Per epoch, dataset k contributes round(weight_k * len_k) examples (a seeded permutation,
    repeated if weight > 1), so primitive sampling ratios are explicit and resume-safe.
    """

    def __init__(self, specs, permute=True, seed=0, limit=None, **proto):
        self.parts = [DecisionDataset(p, permute=permute, seed=seed, limit=limit, **proto) for p, _ in specs]
        self.weights = [float(w) for _, w in specs]
        self.offsets = np.cumsum([0] + [len(d) for d in self.parts])
        self.seed = seed
        self.rows = [r for d in self.parts for r in d.rows]

    def set_epoch(self, epoch):
        for d in self.parts:
            d.set_epoch(epoch)

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, i):
        k = int(np.searchsorted(self.offsets, i, side="right") - 1)
        return self.parts[k][i - int(self.offsets[k])]

    def epoch_indices(self, epoch):
        idx = []
        for k, (d, w) in enumerate(zip(self.parts, self.weights)):
            n = int(round(w * len(d)))
            rng = np.random.default_rng([self.seed, epoch, k])
            reps = -(-n // len(d))
            perm = np.concatenate([rng.permutation(len(d)) for _ in range(reps)])[:n]
            idx.append(perm + int(self.offsets[k]))
        idx = np.concatenate(idx)
        return idx[np.random.default_rng([self.seed, epoch, 999]).permutation(len(idx))]
