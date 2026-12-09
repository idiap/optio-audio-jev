# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import soundfile as sf
import torch

from optio.backbone import last_token_index
from optio.dataset import DecisionDataset, collate_targets
from optio.train import ResumableSampler

JEV = {"style": "jev"}  # these tests read the option text in the Jev-head prompt format, "(k) option"


def DS(*a, **k):
    k.setdefault("prompt", JEV)
    return DecisionDataset(*a, **k)


def _manifest(tmp_path, n=6):
    rows = []
    for i in range(n):
        p = tmp_path / f"a{i}.flac"
        sf.write(p, np.zeros(1600, np.float32), 16000)
        rows.append(dict(id=f"x{i}", primitive="choice", audio=[str(p)], question="q?",
                         candidates=[f"c{j}" for j in range(5)], target=i % 5))
    rows.append(dict(id="s", primitive="score", audio=[str(p)], question="q?", levels=5,
                     score_range=[1, 5], target=4.0))
    m = tmp_path / "m.jsonl"
    m.write_text("\n".join(json.dumps(r) for r in rows))
    return m


def test_permutation_keeps_label_and_is_deterministic(tmp_path):
    ds = DS(_manifest(tmp_path), permute=True, seed=3)
    for i in range(6):
        ex = ds[i]
        k = int(ex["t_choice"].argmax())
        # option text at the target slot is the gold candidate
        assert f"({k}) c{i % 5}" in ex["text"]
        assert ex["order"] == ds[i]["order"]          # deterministic given (seed, epoch, i)
    ds.set_epoch(1)
    assert any(ds[i]["order"] != DS(ds_path := _manifest(tmp_path), permute=True, seed=3)[i]["order"]
               for i in range(6))


def test_no_permutation_at_eval(tmp_path):
    ds = DS(_manifest(tmp_path), permute=False)
    assert ds[2]["order"] == list(range(5)) and int(ds[2]["t_choice"].argmax()) == 2


def test_score_target_collate(tmp_path):
    ds = DS(_manifest(tmp_path))
    t = collate_targets([ds[6]])
    assert t["n"][0] == 5 and torch.isclose(t["t_score"][0, 3], torch.tensor(1.0))  # 4.0 on 1..5 -> level 3


def test_last_token_index_left_and_right_padding():
    m = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 0], [1, 1, 1, 1, 1]])
    assert last_token_index(m).tolist() == [4, 3, 4]


def test_resumable_sampler_resumes_exactly():
    s = ResumableSampler(10, seed=1)
    full = list(s)
    s.start = 4
    assert list(s) == full[4:]


def test_warmup_cosine_matches_lambdalr_and_resumes():
    from optio.train import WarmupCosine, lr_lambda
    p = [torch.nn.Parameter(torch.zeros(1))]
    o1 = torch.optim.AdamW(p, lr=1.0); s1 = torch.optim.lr_scheduler.LambdaLR(o1, lr_lambda(3, 10))
    o2 = torch.optim.AdamW(p, lr=1.0); s2 = WarmupCosine(o2, 3, 10)
    for _ in range(6):
        assert abs(s1.get_last_lr()[0] - s2.get_last_lr()[0]) < 1e-9
        s1.step(); s2.step()
    o3 = torch.optim.AdamW(p, lr=1.0); s3 = WarmupCosine(o3, 3, 10); s3.load_state_dict(s2.state_dict())
    assert s3.get_last_lr() == s2.get_last_lr()


def test_mixture_weights_and_determinism(tmp_path):
    from optio.dataset import MixtureDataset
    m1 = _manifest(tmp_path / "a" if (tmp_path / "a").mkdir() is None else None)
    m2 = _manifest(tmp_path / "b" if (tmp_path / "b").mkdir() is None else None)
    mix = MixtureDataset([(m1, 1.0), (m2, 2.0)], seed=0)
    idx = mix.epoch_indices(0)
    n1 = (idx < len(mix.parts[0])).sum()
    assert n1 == len(mix.parts[0]) and len(idx) - n1 == 2 * len(mix.parts[1])
    assert (mix.epoch_indices(0) == idx).all() and not (mix.epoch_indices(1) == idx).all()
    assert mix[len(mix.parts[0])]["id"] == mix.parts[1][0]["id"]
    s = ResumableSampler(len(mix), 0, mix.epoch_indices)
    full = list(s); s.start = 5
    assert list(s) == full[5:]


def _choice_manifest(tmp_path, n=20, k=13):
    rows = []
    for i in range(n):
        p = tmp_path / f"c{i}.flac"
        sf.write(p, np.zeros(1600, np.float32), 16000)
        rows.append(dict(id=f"x{i}", primitive="choice", audio=[str(p)], question="q?",
                         candidates=[f"class{j}" for j in range(k)], target=i % k))
    m = tmp_path / "choice.jsonl"
    m.write_text("\n".join(json.dumps(r) for r in rows))
    return m


def test_distractors_grow_options_and_overflow(tmp_path):
    distr = [f"distractor {j}" for j in range(100)]
    ds = DS(_choice_manifest(tmp_path), distractors=distr, n_total=30)
    ex = ds[0]
    assert ex["n"] == 30 and f"class0" in ex["text"]
    assert f"({int(ex['t_choice'].argmax())}) class0" in ex["text"]
    big = DS(_choice_manifest(tmp_path), distractors=distr, n_total=80)
    cands, t, info = big._choice_candidates(big.rows[0], 0)
    # more than 64 options: the target grows to n (Optio has no limit); the flag lets the Jev head count it as an error
    assert info["overflow"] and len(cands) == 80 and len(t) == 80 and cands[int(t.argmax())] == "class0"
    assert info["gold"] == int(t.argmax())


def test_exclude_and_only_classes(tmp_path):
    m = _choice_manifest(tmp_path)
    held = {"class0", "class1"}
    tr = DS(m, exclude=held, n_total=4)
    assert all(r["candidates"][r["target"]] not in held for r in tr.rows)
    for i in range(len(tr)):
        assert not any(f") {h}\n" in tr[i]["text"] or tr[i]["text"].endswith(h) for h in held)
    te = DS(m, only=held)
    assert len(te) > 0 and all(r["candidates"][r["target"]] in held for r in te.rows)


def test_duplicate_gold_and_other(tmp_path):
    m = _choice_manifest(tmp_path)
    base = DS(m, n_total=5)
    for mode in ("gold", "other"):
        ds = DS(m, n_total=5, duplicate=mode)
        for i in range(len(ds)):
            r = ds.rows[i]
            gold = r["candidates"][r["target"]]
            c0, _, o0 = base._choice_candidates(r, i)
            ex = ds[i]
            cands, o = ds._duplicate(*base._choice_candidates(r, i), i)[0], ex["order"]
            assert ex["n"] == 6 and len(cands) == 6
            assert cands[o["gold"]] == gold and int(ex["t_choice"].argmax()) == o["gold"]
            # removing the inserted copy gives back the original order
            assert cands[:o["dup_pos"]] + cands[o["dup_pos"] + 1:] == c0
            if mode == "gold":
                assert cands[o["gold_alt"]] == gold and o["gold_alt"] != o["gold"]
                assert cands.count(gold) == 2
            else:
                assert "gold_alt" not in o and cands.count(gold) == 1
                assert cands[o["dup_pos"]] != gold and cands.count(cands[o["dup_pos"]]) == 2


def test_paraphrase_keeps_order_and_target(tmp_path):
    m = _choice_manifest(tmp_path)
    base, ds = DS(m, n_total=5), None
    rows = base.rows
    para_c = {c: f"alt {c}" for c in rows[0]["candidates"]}
    ds = DS(m, n_total=5, para_q={rows[0]["question"]: "other question?"}, para_c=para_c)
    for i in range(len(ds)):
        a, b = base[i], ds[i]
        assert a["order"] == b["order"] and np.array_equal(a["t_choice"], b["t_choice"])
        k = int(b["t_choice"].argmax())
        gold = rows[i]["candidates"][rows[i]["target"]]
        assert f"({k}) alt {gold}" in b["text"] and "other question?" in b["text"]


def test_offq_adds_labels_keeps_gold_and_own_options(tmp_path):
    m = _manifest(tmp_path, n=40)
    rows = [json.loads(l) for l in open(m)]
    for r in rows:
        r["dataset"] = "d"
    m.write_text("\n".join(json.dumps(r) for r in rows))
    extra = [f"o{j}" for j in range(6)]
    ds = DS(m, permute=True, seed=1, offq={"d": extra}, offq_p=0.5, offq_max=3)
    base = DS(m, permute=True, seed=1)
    added = 0
    for i in range(40):
        ex, ex0 = ds[i], base[i]
        own = ex0["cands"]
        gold = own[int(ex0["t_choice"].argmax())]
        assert ex["cands"][int(ex["t_choice"].argmax())] == gold      # same gold text
        assert set(own) <= set(ex["cands"])                            # all own options kept
        new = [c for c in ex["cands"] if c not in own]
        assert set(new) <= set(extra) and len(new) <= 3 and len(set(ex["cands"])) == len(ex["cands"])
        assert ex["n"] == len(ex["cands"]) and ex["t_choice"].sum() == 1.0
        added += bool(new)
        ex2 = ds[i]
        assert ex2["cands"] == ex["cands"]                             # deterministic
    assert 8 <= added <= 32                                            # ~ offq_p of the examples
    # without a list for the dataset nothing changes
    ds2 = DS(m, permute=True, seed=1, offq={"other": extra}, offq_p=1.0)
    assert all(ds2[i]["cands"] == base[i]["cands"] for i in range(40))


def test_para_aug_replaces_options_keeps_target(tmp_path):
    m = _manifest(tmp_path, n=40)
    base = DS(m, permute=True, seed=1)
    labels = {c for i in range(40) for c in base[i]["cands"]}
    para = {l: [f"{l} (p{j})" for j in range(3)] for l in labels}
    ds = DS(m, permute=True, seed=1, para_aug=para, para_aug_p=0.5)
    changed = 0
    for i in range(40):
        ex, ex0 = ds[i], base[i]
        assert ex["n"] == ex0["n"] and (ex["t_choice"] == ex0["t_choice"]).all()   # same order and target
        for c, c0 in zip(ex["cands"], ex0["cands"]):
            assert c == c0 or c in para[c0]                                     # label or one of its paraphrases
        changed += ex["cands"] != ex0["cands"]
        assert ds[i]["cands"] == ex["cands"]                                    # deterministic
    assert 8 <= changed <= 32
    assert all(DS(m, permute=True, seed=1, para_aug=para, para_aug_p=0.0)[i]["cands"] == base[i]["cands"]
               for i in range(40))
