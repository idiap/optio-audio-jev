# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

import torch

from optio.train import pull_to_anchor


def _setup(dtype):
    torch.manual_seed(0)
    m = torch.nn.Linear(64, 64).to(dtype)
    anchor = {n: p.detach().clone() for n, p in m.named_parameters()}
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    opt = torch.optim.SGD(m.parameters(), lr=1e-3)
    return m, anchor, opt


def test_pull_shrinks_deviation_by_rate_fp32():
    m, anchor, opt = _setup(torch.float32)
    before = {n: (p - anchor[n]).clone() for n, p in m.named_parameters()}
    rel = pull_to_anchor(m, anchor, opt, lam=100.0)  # rate = 1e-3 * 100 = 0.1
    assert rel > 0
    for n, p in m.named_parameters():
        assert torch.allclose(p - anchor[n], 0.9 * before[n], atol=1e-6)


def test_pull_unbiased_in_bf16():
    m, anchor, opt = _setup(torch.bfloat16)
    before = sum(float(((p.float() - anchor[n].float()) ** 2).sum()) for n, p in m.named_parameters())
    for _ in range(10):
        pull_to_anchor(m, anchor, opt, lam=100.0)
    after = sum(float(((p.float() - anchor[n].float()) ** 2).sum()) for n, p in m.named_parameters())
    # deviation norm shrinks by ~0.9 per pull: 0.9^10 = 0.349 in norm, 0.122 in squared norm
    assert 0.08 < after / before < 0.18, after / before


def test_pull_too_strong_rejected():
    m, anchor, opt = _setup(torch.float32)
    try:
        pull_to_anchor(m, anchor, opt, lam=2000.0)  # rate 2 >= 1
    except AssertionError:
        return
    raise AssertionError("expected rejection")
