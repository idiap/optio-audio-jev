# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Supervised objectives (paper Sec. 3.2). All inputs are fp32."""
import torch
import torch.nn.functional as F

from .readouts import masked_log_softmax


def choice_loss(logits, n, target):
    """Soft cross-entropy. logits (B, >= n); n (B,) number of options; target (B, 64) probs (zero beyond n)."""
    logp, mask = masked_log_softmax(logits, n)
    return -(target * logp.masked_fill(~mask, 0.0)).sum(-1)


def noul_loss(logit, y):
    """Binary cross-entropy, y in [0, 1] (soft targets allowed)."""
    return F.binary_cross_entropy_with_logits(logit, y, reduction="none")


def score_target(s_norm, k, max_k):
    """Ordinal target over K levels from a normalized score in [0,1].

    Qwen-Audio-Jev does not say how the target is built from a continuous score. We use
    two-hot interpolation between adjacent levels, which preserves the expectation:
    sum_k k t_k = s_norm * (K-1).
    """
    pos = s_norm.clamp(0, 1) * (k - 1).to(s_norm.dtype)
    lo = pos.floor().long().clamp(max=max_k - 1)
    hi = (lo + 1).clamp(max=max_k - 1)
    w_hi = pos - lo.to(pos.dtype)
    t = torch.zeros(s_norm.shape[0], max_k, device=s_norm.device, dtype=s_norm.dtype)
    t.scatter_add_(1, lo[:, None], (1 - w_hi)[:, None])
    t.scatter_add_(1, hi[:, None], w_hi[:, None])
    return t


def score_loss(logits, k, target, lambda_cdf=0.25, lambda_mean=0.10):
    """Cross-entropy + lambda_cdf * CDF distance + lambda_mean * SmoothL1 on the expected level index.
    logits (B, 10); k (B,) levels; target (B, 10) level probs.

    Returns (loss, parts) where parts has C, D, H per example.
    """
    logp, mask = masked_log_softmax(logits, k)
    p = logp.exp() * mask
    C = -(target * logp.masked_fill(~mask, 0.0)).sum(-1)
    P, T = p.cumsum(-1), target.cumsum(-1)
    m = torch.arange(logits.shape[-1], device=logits.device)
    cdf_mask = (m[None, :] <= (k - 2)[:, None]).to(p.dtype)                     # m = 0..K-2
    D = (((P - T) ** 2) * cdf_mask).sum(-1) / (k - 1).to(p.dtype)
    idx = m.to(p.dtype)[None, :]
    s_hat, s_star = (p * idx).sum(-1), (target * idx).sum(-1)
    H = F.smooth_l1_loss(s_hat, s_star, reduction="none", beta=1.0)
    return C + lambda_cdf * D + lambda_mean * H, {"C": C, "D": D, "H": H}


def sft_loss(out, batch, lambda_cdf=0.25, lambda_mean=0.10):
    """Each example uses only its own primitive's loss. Returns mean loss and logs."""
    prim = batch["prim"]
    B = prim.shape[0]
    loss = out["choice"].new_zeros(B)
    logs = {}
    for pid, name in enumerate(("choice", "noul", "score")):
        sel = prim == pid
        if not sel.any():
            continue
        if name == "choice":
            l = choice_loss(out["choice"][sel], batch["n"][sel], batch["t_choice"][sel])
        elif name == "noul":
            l = noul_loss(out["noul"][sel], batch["t_noul"][sel])
        else:
            l, _ = score_loss(out["score"][sel], batch["n"][sel], batch["t_score"][sel], lambda_cdf, lambda_mean)
        loss[sel] = l
        logs[f"loss_{name}"] = l.mean().item()
    return loss.mean(), logs
