# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""RLCD estimator (paper Eqs. 23-32): unbiasedness of the reward and of the policy gradient."""
import torch

from optio.rlcd import batch_policy, brier_rps, kernel, rlcd_terms


def _case(seed=0):
    g = torch.Generator().manual_seed(seed)
    # one Choice (K=5), one Noul (K=2), one Score (K=10, lam=0.25)
    K = torch.tensor([5, 2, 10])
    y = torch.tensor([3, 1, 6])
    lam = torch.tensor([0.0, 0.0, 0.25])
    z = torch.randn(3, 10, generator=g)
    return z, K, y, lam


def _logp(z, K):
    ar = torch.arange(z.shape[1])
    return torch.log_softmax(z.masked_fill(ar[None] >= K[:, None], float("-inf")), -1)


def test_kernel_ordinal_term():
    K, lam = torch.tensor(5), torch.tensor(0.25)
    for a in range(5):
        for b in range(5):
            ref = float(a == b) + 0.25 / 4 * sum((a <= h) and (b <= h) for h in range(4))
            assert abs(kernel(torch.tensor(a), torch.tensor(b), K, lam).item() - ref) < 1e-6


def test_expected_reward_is_negative_brier_rps():
    z, K, y, lam = _case()
    R = 3000
    lp = _logp(z, K).repeat(R, 1)
    g = torch.Generator().manual_seed(1)
    _, info = rlcd_terms(lp, K.repeat(R), y.repeat(R), lam.repeat(R), M=32, eps=0.05, generator=g)
    J = info["J"].view(R, 3).mean(0)
    ref = -brier_rps(_logp(z, K).exp().nan_to_num(0.0), K, y, lam)
    assert torch.allclose(J, ref, atol=0.02), (J, ref)


def test_expected_gradient_matches_brier_rps_gradient():
    z, K, y, lam = _case(2)
    R = 4000
    zr = z.repeat(R, 1).requires_grad_(True)
    g = torch.Generator().manual_seed(3)
    loss, _ = rlcd_terms(_logp(zr, K.repeat(R)), K.repeat(R), y.repeat(R), lam.repeat(R), 32, 0.05, g)
    loss.sum().backward()
    grad_mc = zr.grad.view(R, 3, -1).mean(0)
    zz = z.clone().requires_grad_(True)
    brier_rps(_logp(zz, K).exp().nan_to_num(0.0), K, y, lam).sum().backward()
    ar = torch.arange(z.shape[1])
    m = ar[None] < K[:, None]
    err = (grad_mc - zz.grad)[m].abs().max()
    scale = zz.grad[m].abs().max()
    assert err < 0.05 * scale + 0.01, (grad_mc, zz.grad)


def test_batch_policy_noul_and_score_outcomes():
    out = {"choice": torch.zeros(2, 64), "noul": torch.tensor([2.0, -1.0]), "score": torch.zeros(2, 10)}
    batch = {"prim": torch.tensor([1, 2]), "n": torch.tensor([2, 5]), "t_choice": torch.zeros(2, 64),
             "t_noul": torch.tensor([0.9, 0.0]), "s_norm": torch.tensor([0.0, 0.6]),
             "t_score": torch.zeros(2, 10)}
    logp, K, y, lam, T = batch_policy(out, batch)
    assert K.tolist() == [2, 5] and y.tolist() == [1, 2] and lam.tolist() == [0.0, 0.25]
    assert abs(logp[0, :2].exp().sum().item() - 1) < 1e-6
    assert abs(logp[0, 1].exp().item() - torch.sigmoid(torch.tensor(2.0)).item()) < 1e-6


def test_soft_target_gradient_matches_soft_brier_rps():
    z, K, y, lam = _case(4)
    g0 = torch.Generator().manual_seed(5)
    T = torch.rand(3, 10, generator=g0) * (torch.arange(10)[None] < K[:, None])
    T = T / T.sum(-1, keepdim=True)
    R = 4000
    zr = z.repeat(R, 1).requires_grad_(True)
    g = torch.Generator().manual_seed(6)
    loss, info = rlcd_terms(_logp(zr, K.repeat(R)), K.repeat(R), y.repeat(R), lam.repeat(R), 32, 0.05, g,
                            T.repeat(R, 1))
    loss.sum().backward()
    grad_mc = zr.grad.view(R, 3, -1).mean(0)
    zz = z.clone().requires_grad_(True)
    brier_rps(_logp(zz, K).exp().nan_to_num(0.0), K, y, lam, T).sum().backward()
    m = torch.arange(10)[None] < K[:, None]
    assert (grad_mc - zz.grad)[m].abs().max() < 0.05 * zz.grad[m].abs().max() + 0.01
