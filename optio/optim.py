# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""AdamW for bf16 weights with stochastic rounding (single-GPU full fine-tuning).

Plain AdamW on bf16 weights rounds most lr~1e-5 updates away (bf16 has 8 mantissa bits).
Here the update is computed in fp32 and written back to bf16 with stochastic rounding, so
it is unbiased in expectation. Moments are stored in bf16 too (also stochastically rounded)
for parameters with >= `bf16_state_min` elements, to fit a 7B model on one 80 GB GPU.
fp32 parameters (head, LoRA) get ordinary fp32 AdamW.
"""
import torch

CHUNK = 1 << 24  # 16M elements per chunk


def stochastic_round_to_bf16(x_f32):
    """Round fp32 -> bf16 stochastically: add uniform noise to the 16 truncated bits."""
    bits = x_f32.view(torch.int32)
    noise = torch.randint_like(bits, 0, 1 << 16)
    return ((bits + noise) & -65536).view(torch.float32).to(torch.bfloat16)


class AdamWSR(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, bf16_state_min=4096):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self.bf16_state_min = bf16_state_min

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            lr, (b1, b2), eps, wd = g["lr"], g["betas"], g["eps"], g["weight_decay"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                low = p.dtype == torch.bfloat16 and p.numel() >= self.bf16_state_min
                if not st:
                    st["step"] = 0
                    sdt = torch.bfloat16 if low else torch.float32
                    st["m"] = torch.zeros_like(p, dtype=sdt)
                    st["v"] = torch.zeros_like(p, dtype=sdt)
                st["step"] += 1
                t = st["step"]
                bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
                pf, gf, mf, vf = p.view(-1), p.grad.view(-1), st["m"].view(-1), st["v"].view(-1)
                for i in range(0, pf.numel(), CHUNK):  # chunked: bounded fp32 temporaries
                    sl = slice(i, i + CHUNK)
                    grad = gf[sl].float()
                    m = mf[sl].float().mul_(b1).add_(grad, alpha=1 - b1)
                    v = vf[sl].float().mul_(b2).addcmul_(grad, grad, value=1 - b2)
                    del grad
                    w = pf[sl].float()
                    if wd:
                        w.mul_(1 - lr * wd)
                    w.addcdiv_(m, (v / bc2).sqrt_().add_(eps), value=-lr / bc1)
                    pf[sl].copy_(stochastic_round_to_bf16(w) if p.dtype == torch.bfloat16 else w)
                    if low:
                        mf[sl].copy_(stochastic_round_to_bf16(m)); vf[sl].copy_(stochastic_round_to_bf16(v))
                    else:
                        mf[sl].copy_(m); vf[sl].copy_(v)
