# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Reinforcement learning for calibrated decisions (RLCD; Qwen-Audio-Jev Sec. 3.2, Eqs. 23-32): sampled-action REINFORCE on a
one-step contextual bandit whose expected reward is the negative Brier (+ ranked-probability
for Score) discrepancy.

Per question i with K_i outcomes and policy p (Choice: candidates, Noul: (1-p, p), Score: levels):
  behaviour  mu = (1-eps) p + eps/K                                            Eq. 23
  weights    w_r = p(a_r) / mu(a_r),  a_1..a_M ~ mu (with replacement)         Eq. 24
  kernel     H(a,b) = 1[a=b] + lam/(K-1) * sum_{h=0}^{K-2} 1[a<=h] 1[b<=h]    Eq. 27
             (lam = 0.25 for Score, 0 otherwise); the sum equals max(0, K-1-max(a,b))
  return     G_r = 2 c(a_r) - 2/(M-1) sum_{s!=r} w_s H(a_r, a_s),  c(a) = H(a, y)          Eq. 30
  baseline   b_r = 2/(M-1) sum_{s!=r} w_s c(a_s)
                   - 2/((M-1)(M-2)) sum_{s!=r} sum_{t not in {r,s}} w_s w_t H(a_s, a_t)     Eq. 31
  loss       -(1/M) sum_r sg[w_r (G_r - b_r)] log p(a_r)                                      Eq. 32
The expected surrogate gradient equals grad(B + lam D) (Eqs. 25, 26, 29); see tests/test_rlcd.py.

Outcomes y are hard: Choice = argmax target, Noul = round(target), Score = nearest level of the
normalized score (Qwen-Audio-Jev uses t_ik = 1[k = y_i]).
"""
import torch

from .readouts import masked_log_softmax

MAX_K = 64


def kernel(a, b, K, lam):
    """H(a, b) for integer tensors a, b broadcastable; K, lam broadcastable."""
    Kf = K.to(torch.float32)
    ordinal = (K - 1 - torch.maximum(a, b)).clamp(min=0).to(torch.float32)
    return (a == b).to(torch.float32) + lam * ordinal / (Kf - 1).clamp(min=1)


def rlcd_terms(logp, K, y, lam, M=32, eps=0.05, generator=None, T=None):
    """logp (B, Kmax) log-probs (-inf beyond K); K, y (B,) long; lam (B,) float.
    T (B, Kmax), optional soft outcome distribution: c(a) = sum_k T_k H(a, k) instead of H(a, y).
    H is linear in the outcome, so the estimator then targets B + lam D against T.

    Returns (loss per example (B,), info dict). Gradients flow only through log p(a_r).
    """
    B, Kmax = logp.shape
    ar = torch.arange(Kmax, device=logp.device)
    valid = ar[None, :] < K[:, None]
    p = logp.exp().masked_fill(~valid, 0.0)
    with torch.no_grad():
        mu = (1 - eps) * p.detach() + eps * valid.float() / K[:, None].float()        # Eq. 23
        a = torch.multinomial(mu, M, replacement=True, generator=generator)        # (B, M)
        w = p.detach().gather(1, a) / mu.gather(1, a)                               # Eq. 24
        Kb, lb = K[:, None], lam[:, None]
        if T is None:
            c = kernel(a, y[:, None], Kb, lb)                                       # (B, M)
        else:
            Hk = kernel(a[:, :, None], ar[None, None, :], K[:, None, None], lam[:, None, None])
            c = (Hk * T[:, None, :].float()).sum(-1)
        Hm = kernel(a[:, :, None], a[:, None, :], K[:, None, None], lam[:, None, None])  # (B, M, M)
        off = ~torch.eye(M, dtype=torch.bool, device=logp.device)
        wH = (Hm * w[:, None, :] * off).sum(-1)                  # sum_{s!=r} w_s H(a_r, a_s)
        G = 2 * c - 2 / (M - 1) * wH                                                # Eq. 30
        S = (Hm * w[:, :, None] * w[:, None, :] * off).sum((-1, -2))   # sum_{s!=t} w_s w_t H
        pair_r = S[:, None] - 2 * w * wH                         # drop all pairs that involve r
        wc = (w * c).sum(-1, keepdim=True) - w * c
        b = 2 / (M - 1) * wc - 2 / ((M - 1) * (M - 2)) * pair_r                     # Eq. 31
        adv = w * (G - b)
        q = kernel(y, y, K, lam) if T is None else (T.float() * kernel(ar[None], ar[None], K[:, None], lam[:, None])).sum(-1)
        J = 2 / M * (w * c).sum(-1) - q - S / (M * (M - 1))                        # Eq. 28
    loss = -(adv * logp.gather(1, a)).mean(-1)                                       # Eq. 32
    return loss, {"J": J, "adv_abs": adv.abs().mean(-1)}


def brier_rps(p, K, y, lam, T=None):
    """B_i + lam_i D_i (Eqs. 25-26), differentiable; p (B, Kmax) zero beyond K; T: soft target."""
    Kmax = p.shape[1]
    ar = torch.arange(Kmax, device=p.device)
    t = (ar[None, :] == y[:, None]).float() if T is None else T.float()
    Bri = ((p - t) ** 2).sum(-1)
    hmask = (ar[None, :] <= (K - 2)[:, None]).float()
    D = (((p.cumsum(-1) - t.cumsum(-1)) ** 2) * hmask).sum(-1) / (K - 1).clamp(min=1).float()
    return Bri + lam * D


def batch_policy(out, batch, lam_score=0.25):
    """Per-example log-policy, K, hard outcome y and lam from readout outputs and targets."""
    prim, n = batch["prim"], batch["n"]
    B = prim.shape[0]
    dev = out["choice"].device
    Kmax = max(MAX_K, out["choice"].shape[1])  # Optio: any number of options
    logp = torch.full((B, Kmax), float("-inf"), device=dev)
    K = torch.where(prim == 1, torch.full_like(n, 2), n).to(dev)
    y = torch.zeros(B, dtype=torch.long, device=dev)
    lam = torch.zeros(B, device=dev)
    T = torch.zeros(B, Kmax, device=dev)
    for pid in range(3):
        sel = prim.to(dev) == pid
        if not sel.any():
            continue
        if pid == 0:
            lp, _ = masked_log_softmax(out["choice"][sel].float(), n[sel].to(dev))
            logp[sel, : lp.shape[1]] = lp
            tc = batch["t_choice"][sel.cpu()].to(dev)
            y[sel] = tc.argmax(-1)
            T[sel, : tc.shape[1]] = tc
        elif pid == 1:
            z = out["noul"][sel].float()
            logp[sel, 0] = torch.nn.functional.logsigmoid(-z)
            logp[sel, 1] = torch.nn.functional.logsigmoid(z)
            tn = batch["t_noul"][sel.cpu()].float().to(dev)
            y[sel] = (tn >= 0.5).long()
            T[sel, 0], T[sel, 1] = 1 - tn, tn
        else:
            lp, _ = masked_log_softmax(out["score"][sel].float(), n[sel].to(dev))
            logp[sel, : lp.shape[1]] = lp
            k = n[sel.cpu()].float()
            y[sel] = (batch["s_norm"][sel.cpu()].clamp(0, 1) * (k - 1)).round().long().to(dev)
            lam[sel] = lam_score
            ts = batch["t_score"][sel.cpu()].to(dev)
            T[sel, : ts.shape[1]] = ts
    return logp, K, y, lam, T


def rlcd_loss(out, batch, M=32, eps=0.05, lam_score=0.25, generator=None, soft=False):
    """soft=False: hard outcome y (the paper). soft=True: outcome distribution = the SFT targets."""
    logp, K, y, lam, T = batch_policy(out, batch, lam_score)
    T = T if soft else None
    loss, info = rlcd_terms(logp, K, y, lam, M, eps, generator, T)
    with torch.no_grad():
        p = logp.exp().nan_to_num(0.0)
        cal = brier_rps(p, K, y, lam, T)
    return loss.mean(), {"rl_J": info["J"].mean().item(), "brier_rps": cal.mean().item()}
