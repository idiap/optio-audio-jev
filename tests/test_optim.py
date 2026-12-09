# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

import torch

from optio.optim import AdamWSR, stochastic_round_to_bf16


def test_stochastic_rounding_is_unbiased():
    torch.manual_seed(0)
    x = torch.full((200000,), 1.0 + 1e-3)       # not representable in bf16 (eps ~ 7.8e-3)
    assert torch.bfloat16 and float(x[0].to(torch.bfloat16)) == 1.0   # nearest rounding loses it
    r = stochastic_round_to_bf16(x).float()
    assert abs(r.mean().item() - (1.0 + 1e-3)) < 2e-4


def test_small_updates_survive_in_bf16():
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.ones(100000, dtype=torch.bfloat16))
    opt = AdamWSR([p], lr=1e-4)
    for _ in range(50):
        p.grad = torch.ones_like(p)
        opt.step()
    # Adam step ~ lr per iteration -> expected value 1 - 50e-4 = 0.995
    assert abs(p.float().mean().item() - 0.995) < 5e-4
    q = torch.nn.Parameter(torch.ones(100000, dtype=torch.bfloat16))
    o2 = torch.optim.AdamW([q], lr=1e-4, weight_decay=0.0)
    for _ in range(50):
        q.grad = torch.ones_like(q); o2.step()
    assert q.float().mean().item() > 0.999          # plain bf16 AdamW loses most updates


def test_matches_adamw_for_fp32():
    torch.manual_seed(0)
    a = torch.nn.Parameter(torch.randn(10)); b = torch.nn.Parameter(a.detach().clone())
    oa = AdamWSR([a], lr=1e-2, weight_decay=0.1); ob = torch.optim.AdamW([b], lr=1e-2, weight_decay=0.1)
    for _ in range(5):
        g = torch.randn(10); a.grad = g.clone(); b.grad = g.clone(); oa.step(); ob.step()
    assert torch.allclose(a, b, atol=1e-6)
