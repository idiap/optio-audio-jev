# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

import math

import torch

from optio.readouts import masked_log_softmax
from optio.losses import choice_loss, sft_loss, noul_loss, score_loss, score_target


def test_masked_softmax_ignores_unused_slots():
    logits = torch.tensor([[1.0, 2.0, 100.0, 100.0]])
    logp, _ = masked_log_softmax(logits, torch.tensor([2]))
    p = logp.exp()
    assert torch.allclose(p[0, :2].sum(), torch.tensor(1.0))
    assert p[0, 2:].sum() == 0
    assert math.isclose(p[0, 1].item(), math.exp(2) / (math.exp(1) + math.exp(2)), rel_tol=1e-6)


def test_choice_loss_is_ce_over_valid_candidates():
    logits = torch.randn(3, 64)
    logits[:, 5:] = 1e3  # must be ignored with n=5
    n = torch.tensor([5, 5, 5])
    y = torch.tensor([0, 3, 4])
    t = torch.zeros(3, 64).scatter_(1, y[:, None], 1.0)
    ref = torch.nn.functional.cross_entropy(logits[:, :5], y, reduction="none")
    assert torch.allclose(choice_loss(logits, n, t), ref, atol=1e-5)


def test_noul_soft_target():
    z, y = torch.tensor([0.3]), torch.tensor([0.7])
    p = torch.sigmoid(z)
    ref = -(0.7 * torch.log(p) + 0.3 * torch.log(1 - p))
    assert torch.allclose(noul_loss(z, y), ref, atol=1e-6)


def test_score_target_two_hot_preserves_mean():
    s = torch.tensor([0.0, 1.0, 0.3, 0.55])
    k = torch.tensor([5, 5, 5, 10])
    t = score_target(s, k, 10)
    assert torch.allclose(t.sum(-1), torch.ones(4))
    mean = (t * torch.arange(10.0)).sum(-1)
    assert torch.allclose(mean, s * (k - 1), atol=1e-6)
    assert t[0, 0] == 1 and t[1, 4] == 1
    assert t[2, 5:].sum() == 0  # nothing beyond K for K=5


def test_score_loss_matches_hand_computation():
    K = 4
    logits = torch.zeros(1, 10)
    logits[0, :K] = torch.tensor([0.0, 1.0, 2.0, 0.5])
    logits[0, K:] = 50.0  # masked out
    t = torch.zeros(1, 10)
    t[0, 2] = 1.0
    loss, parts = score_loss(logits, torch.tensor([K]), t)
    p = torch.softmax(logits[0, :K], 0)
    C = -torch.log(p[2])
    P, T = p.cumsum(0)[: K - 1], torch.tensor([0.0, 0.0, 1.0])
    D = ((P - T) ** 2).sum() / (K - 1)
    e = (p * torch.arange(K)).sum() - 2.0
    H = 0.5 * e**2 if e.abs() < 1 else e.abs() - 0.5
    assert torch.allclose(parts["C"][0], C, atol=1e-5)
    assert torch.allclose(parts["D"][0], D, atol=1e-6)
    assert torch.allclose(parts["H"][0], H, atol=1e-6)
    assert torch.allclose(loss[0], C + 0.25 * D + 0.10 * H, atol=1e-5)


def test_sft_loss_routes_by_primitive():
    out = {"choice": torch.randn(3, 64), "noul": torch.randn(3), "score": torch.randn(3, 10)}
    batch = {
        "prim": torch.tensor([0, 1, 2]),
        "n": torch.tensor([4, 2, 5]),
        "t_choice": torch.zeros(3, 64).index_put_((torch.tensor([0]), torch.tensor([1])), torch.tensor(1.0)),
        "t_noul": torch.tensor([0.0, 1.0, 0.0]),
        "t_score": score_target(torch.tensor([0.0, 0.0, 0.5]), torch.tensor([2, 2, 5]), 10),
    }
    loss, logs = sft_loss(out, batch)
    ref = (choice_loss(out["choice"][:1], batch["n"][:1], batch["t_choice"][:1])[0]
           + noul_loss(out["noul"][1:2], batch["t_noul"][1:2])[0]
           + score_loss(out["score"][2:], batch["n"][2:], batch["t_score"][2:])[0][0]) / 3
    assert torch.allclose(loss, ref, atol=1e-5)
    assert set(logs) == {"loss_choice", "loss_noul", "loss_score"}


def test_standardized_jev_head_is_affine_in_h():
    from optio.readouts import JevHead
    torch.manual_seed(0)
    head = JevHead(8)
    for lin in (head.choice, head.noul, head.score):
        torch.nn.init.normal_(lin.weight); torch.nn.init.normal_(lin.bias)
    head.calibrate([torch.randn(100, 8) * 5 + 3])
    h1, h2 = torch.randn(1, 8), torch.randn(1, 8)
    f = lambda h: head(h)["choice"]
    assert torch.allclose(f(0.3 * h1 + 0.7 * h2), 0.3 * f(h1) + 0.7 * f(h2), atol=1e-4)
