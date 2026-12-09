# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Decision readouts: Optio (ours) and the Jev decision head of Qwen-Audio-Jev (baseline, our reimplementation).

Both turn the backbone's hidden states into logits for the three decision types (Choice, yes/no, Score) and
return the same dict, so losses, RLCD and evaluation are shared:
    {"choice": (B, >= 64), "score": (B, 10), "noul": (B,)}     (entries beyond a question's options are masked)
"noul" is the yes/no logit (Qwen-Audio-Jev's name for yes/no decisions).

Optio. Every option k is followed by a new special token [OPT] (optio.prompts). With q the state at the decision
position (the last prompt token) and o_k the state at the k-th [OPT],
    z_k = (A q') . (B o_k') / sqrt(r),      A, B in R^{r x d},   p = softmax_k z_k
where q', o_k' are standardized states. One A and one B serve every option and decision type: a Choice question
has n options, a yes/no question the two options (no, yes), and a rating question one option per level. The
[OPT] embedding is a trained vector, swapped in by a forward hook on the backbone's input embedding.

Jev head. One linear map per decision type on the state h at the decision position: 64 rows for Choice, 1 for
yes/no, 10 for Score. Rows beyond the option counts seen in training never receive gradient.

States are standardized with fixed means and standard deviations (calibrate(), from training examples at
initialization): the raw final-layer states are nearly the same large vector for every input, which makes
Adam on raw states oscillate. Standardization is an affine reparameterization, so the readouts' function
classes are unchanged.
"""
import math

import torch
import torch.nn as nn

from .backbone import last_token_index

PRIMITIVES = ("choice", "noul", "score")
PRIM_ID = {p: i for i, p in enumerate(PRIMITIVES)}
MAX_CHOICE = 64   # Jev head Choice rows (Optio has no limit)
MAX_SCORE = 10    # rating levels (2..10)
OPT_TOKEN = "[OPT]"


def apply_temperature(out, temperature):
    """Divide each decision type's logits by its temperature ({"choice": T, "noul": T, "score": T}, written by
    optio-calibrate); types without one, or temperature None, are unchanged. Answers do not change, only the
    probabilities."""
    if not temperature:
        return out
    return {k: v / float(temperature[k]) if temperature.get(k) else v for k, v in out.items()}


def masked_log_softmax(logits, n):
    """log-softmax over the first n[b] entries of each row; other entries get -inf."""
    ar = torch.arange(logits.shape[-1], device=logits.device)
    mask = ar[None, :] < n[:, None]
    return torch.log_softmax(logits.masked_fill(~mask, float("-inf")), dim=-1), mask


# ------------------------------------------------------------------------------------------------ Jev head
class JevHead(nn.Module):
    """z = W (h - mu) / sigma + b per decision type (Qwen-Audio-Jev's affine heads, standardized input)."""

    def __init__(self, d_model, max_choice=MAX_CHOICE, max_score=MAX_SCORE):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d_model))
        self.register_buffer("sigma", torch.ones(d_model))
        self.choice = nn.Linear(d_model, max_choice)
        self.noul = nn.Linear(d_model, 1)
        self.score = nn.Linear(d_model, max_score)
        for lin in (self.choice, self.noul, self.score):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def attach(self, bb):
        return self

    def forward(self, h):
        h = (h.float() - self.mu) / self.sigma
        return {"choice": self.choice(h), "noul": self.noul(h).squeeze(-1), "score": self.score(h)}

    def readout(self, bb, inputs, n=None, prim=None):
        dev = self.mu.device
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            h = bb(inputs)
        return self(h)

    def calib_sample(self, bb, inputs):
        dev = self.mu.device
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            return bb(inputs).float()

    @torch.no_grad()
    def calibrate(self, samples, min_sigma=1e-2):
        H = torch.cat(samples).float()
        self.mu.copy_(H.mean(0))
        self.sigma.copy_(H.std(0).clamp_min(min_sigma))

    def trained_rows(self):
        """Number of leading Choice rows / Score levels that moved from their zero initialization."""
        def count(lin):
            moved = (lin.weight.detach().abs().sum(1) + lin.bias.detach().abs()) > 0
            idx = torch.nonzero(moved).flatten()
            return int(idx.max()) + 1 if len(idx) else 0
        return {"choice": count(self.choice), "score": count(self.score)}


# ------------------------------------------------------------------------------------------------ Optio
def add_opt_token(tokenizer):
    """Add [OPT] as a special token (idempotent); returns its id."""
    if OPT_TOKEN not in tokenizer.get_vocab():
        tokenizer.add_tokens([OPT_TOKEN], special_tokens=True)
    tid = tokenizer.convert_tokens_to_ids(OPT_TOKEN)
    assert tokenizer.encode(f"#0: {OPT_TOKEN}", add_special_tokens=False)[-1] == tid
    return tid


class OptioHead(nn.Module):
    def __init__(self, d_model, rank=0, init="tied", init_scale=0.1):
        """rank: width r of the optional maps A, B. 0 (default; the released Qwen2-Audio model): no maps,
        z_k = q'.o_k' * exp(s) / sqrt(d) with one learned scale s. r > 0 (the released Qwen3-Omni model, r = 64):
        z_k = (A q').(B o_k') / sqrt(r), q', o_k' standardised states.
        init (r > 0): tied (A = init_scale * B, B random with std 1/sqrt(d): z_k starts as a scaled similarity of
        q' and o_k', and both maps get gradient from the first step) | zero (A = 0: every option starts with the
        same score)."""
        super().__init__()
        assert init in ("zero", "tied"), init
        assert rank >= 0, rank
        self.rank, self.d = rank, d_model
        for side in ("q", "o"):
            self.register_buffer(f"mu_{side}", torch.zeros(d_model))
            self.register_buffer(f"sigma_{side}", torch.ones(d_model))
        if rank == 0:
            self.log_scale = nn.Parameter(torch.zeros(()))
        else:
            # ModuleLists of one map each: keeps the parameter names (A.0.weight, B.0.weight) of the paper's checkpoints
            self.A = nn.ModuleList([nn.Linear(d_model, rank, bias=False)])
            self.B = nn.ModuleList([nn.Linear(d_model, rank, bias=False)])
            nn.init.normal_(self.B[0].weight, std=1.0 / math.sqrt(d_model))
            with torch.no_grad():
                if init == "tied":
                    self.A[0].weight.copy_(init_scale * self.B[0].weight)
                else:
                    self.A[0].weight.zero_()
        self.opt_embed = nn.Parameter(torch.zeros(d_model))
        self.opt_id = None

    # ---- backbone wiring --------------------------------------------------
    def attach(self, bb, init_word="option"):
        """Register [OPT] with the backbone's tokenizer and swap its embedding in (once per backbone instance).
        opt_embed starts as the embedding of init_word; a checkpoint load overwrites it."""
        tok = bb.processor.tokenizer
        self.opt_id = add_opt_token(tok)
        emb = bb.model.get_input_embeddings()
        assert self.opt_id < emb.weight.shape[0], "[OPT] id beyond the embedding table"
        if init_word is not None:
            ids = tok.encode(init_word, add_special_tokens=False)
            with torch.no_grad():
                self.opt_embed.copy_(emb.weight[ids].float().mean(0))

        def hook(module, args, out):
            m = args[0] == self.opt_id
            if not m.any():
                return out
            return torch.where(m[..., None], self.opt_embed.to(out.dtype), out)

        self._hook = emb.register_forward_hook(hook)
        return self

    # ---- states and scoring ----------------------------------------------
    def states(self, bb, inputs):
        """(q (B, d), O (B, W, d), counts (B,)) in fp32; O is zero-padded beyond each row's [OPT] count."""
        dev = inputs["input_ids"].device
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            H = bb.states(inputs)
        ids, am = inputs["input_ids"], inputs["attention_mask"]
        B = H.shape[0]
        q = H[torch.arange(B, device=H.device), last_token_index(am)].float()
        is_opt = (ids == self.opt_id) & am.bool()
        counts = is_opt.sum(1)
        W = max(int(counts.max()), 1)
        slot = (is_opt.cumsum(1) - 1).clamp(min=0)  # k-th [OPT] of a row -> slot k
        O = H.new_zeros(B, W, H.shape[-1])
        b_idx, t_idx = torch.nonzero(is_opt, as_tuple=True)
        O[b_idx, slot[b_idx, t_idx]] = H[b_idx, t_idx]
        return q, O.float(), counts

    def logits(self, q, O):
        qs, Os = (q - self.mu_q) / self.sigma_q, (O - self.mu_o) / self.sigma_o
        if self.rank == 0:
            return torch.einsum("bd,bwd->bw", qs, Os) * self.log_scale.exp() / math.sqrt(self.d)
        Q, K = self.A[0](qs), self.B[0](Os)                                    # (B, r), (B, W, r)
        return torch.einsum("br,bwr->bw", Q, K) / math.sqrt(self.rank)

    def readout(self, bb, inputs, n, prim=None):
        q, O, counts = self.states(bb, inputs)
        assert torch.equal(counts.cpu(), n.cpu()), f"[OPT] count {counts.tolist()} != options {n.tolist()}"
        return self.pack(self.logits(q, O))

    @staticmethod
    def pack(z):
        """Option logits (B, W) -> the shared output dict. yes/no: logit = z_yes - z_no (2-way softmax = sigmoid)."""
        B, W = z.shape
        zc = z.new_zeros(B, max(MAX_CHOICE, W))
        zc[:, :W] = z
        zs = z.new_zeros(B, MAX_SCORE)
        zs[:, :min(W, MAX_SCORE)] = z[:, :MAX_SCORE]
        zn = z[:, 1] - z[:, 0] if W >= 2 else z.new_zeros(B)
        return {"choice": zc, "score": zs, "noul": zn}

    def calib_sample(self, bb, inputs):
        q, O, counts = self.states(bb, inputs)
        m = torch.arange(O.shape[1], device=O.device)[None, :] < counts[:, None]
        return q, O[m]

    @torch.no_grad()
    def calibrate(self, samples, min_sigma=1e-2):
        Q = torch.cat([s[0] for s in samples]).float()
        O = torch.cat([s[1] for s in samples]).float()
        self.mu_q.copy_(Q.mean(0)); self.sigma_q.copy_(Q.std(0).clamp_min(min_sigma))
        self.mu_o.copy_(O.mean(0)); self.sigma_o.copy_(O.std(0).clamp_min(min_sigma))

    def trained_rows(self):
        return None  # no fixed-size rows
