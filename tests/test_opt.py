# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

import math
import pytest
import torch

from optio import prompts
from optio.losses import sft_loss
from optio.readouts import OPT_TOKEN, OptioHead as OptHead, add_opt_token


def test_prompt_grouped_choice_score_noul():
    c = prompts.serialize({"primitive": "choice", "question": "Which?", "candidates": ["a cafe", "a park"]}, layout="grouped")
    assert c.split("\n") == ["Question: Which?", "Task: choice", "Options:", "#0: a cafe", "#1: a park",
                             "Select the single best option.", f"#0: {OPT_TOKEN}", f"#1: {OPT_TOKEN}"]
    s = prompts.serialize({"primitive": "score", "question": "Q?", "levels": 5,
                           "criteria": "0 = bad, 4 = excellent"}, layout="grouped")
    assert "#0: bad" in s and "#1: 1" in s and "#4: excellent" in s and s.count(OPT_TOKEN) == 5
    n = prompts.serialize({"primitive": "noul", "question": "Q?", "true_meaning": "same speaker"}, layout="grouped")
    assert "#0: no" in n and "#1: yes" in n and "(yes means: same speaker)" in n and n.count(OPT_TOKEN) == 2


def test_prompt_inline():
    c = prompts.serialize({"primitive": "choice", "question": "Which?", "candidates": ["x", "y"]})
    assert c.split("\n") == ["Question: Which?", "Task: choice", "Options:", f"#0: x {OPT_TOKEN}", f"#1: y {OPT_TOKEN}",
                             "Select the single best option."]


class ToyTok:
    def __init__(self):
        self.v = {"<pad>": 0}

    def get_vocab(self):
        return dict(self.v)

    def add_tokens(self, toks, special_tokens=False):
        for t in toks:
            self.v.setdefault(t, len(self.v))

    def convert_tokens_to_ids(self, t):
        return self.v[t]

    def encode(self, text, add_special_tokens=False):
        return [self.v.setdefault(w, len(self.v)) for w in text.split()]


class ToyBB(torch.nn.Module):
    """states = embedding(ids) + a position code, so the gather order is checkable."""
    d_model = 16

    def __init__(self):
        super().__init__()
        self.processor = type("P", (), {"tokenizer": ToyTok()})()
        self.emb = torch.nn.Embedding(64, self.d_model)
        self.model = type("M", (), {"get_input_embeddings": lambda _s: self.emb})()

    def states(self, inputs):
        T = inputs["input_ids"].shape[1]
        return self.emb(inputs["input_ids"]) + torch.arange(T)[None, :, None].float() * 0.01


def _inputs(bb, texts):
    tok = bb.processor.tokenizer
    ids = [tok.encode(t) for t in texts]
    L = max(map(len, ids))
    pad = [[0] * (L - len(x)) + x for x in ids]                      # left padding, as the backbones
    am = [[0] * (L - len(x)) + [1] * len(x) for x in ids]
    return {"input_ids": torch.tensor(pad), "attention_mask": torch.tensor(am)}


def test_states_gather_and_hook():
    torch.manual_seed(0)
    bb = ToyBB(); head = OptHead(16, rank=8, init="zero").attach(bb, init_word="option")
    assert torch.allclose(head.opt_embed, bb.emb.weight[bb.processor.tokenizer.v["option"]])
    texts = [f"q a b #0: {OPT_TOKEN} #1: {OPT_TOKEN} end", f"q #0: {OPT_TOKEN} #1: {OPT_TOKEN} #2: {OPT_TOKEN} go"]
    inp = _inputs(bb, texts)
    q, O, counts = head.states(bb, inp)
    assert counts.tolist() == [2, 3] and O.shape == (2, 3, 16)
    ids = inp["input_ids"]
    pos = [torch.nonzero(ids[b] == head.opt_id).flatten().tolist() for b in range(2)]
    for b in range(2):
        for k, t in enumerate(pos[b]):   # the marker's state is the swapped-in opt_embed + its position code
            assert torch.allclose(O[b, k], head.opt_embed.detach() + t * 0.01, atol=1e-6)
    assert torch.equal(O[0, 2], torch.zeros(16))                      # padding beyond the count
    assert torch.allclose(q[1], bb.emb.weight[bb.processor.tokenizer.v["go"]] + (ids.shape[1] - 1) * 0.01)


def test_zero_init_uniform_and_pack():
    bb = ToyBB(); head = OptHead(16, rank=8, init="zero").attach(bb)
    inp = _inputs(bb, [f"q #0: {OPT_TOKEN} #1: {OPT_TOKEN} #2: {OPT_TOKEN} x"])
    o = head.readout(bb, inp, torch.tensor([3]))
    assert o["choice"].shape == (1, 64) and o["score"].shape == (1, 10) and o["noul"].shape == (1,)
    assert torch.all(o["choice"] == 0)                                 # A = 0: all options equal at init
    z = torch.tensor([[1.0, 3.0, -2.0]])
    p = OptHead.pack(z)
    assert p["noul"].item() == 2.0 and p["choice"][0, :3].tolist() == [1.0, 3.0, -2.0]


def test_gradients_reach_every_part():
    torch.manual_seed(0)
    bb = ToyBB(); head = OptHead(16, rank=8, init="zero").attach(bb)
    torch.nn.init.normal_(head.A[0].weight)                               # past step 0
    inp = _inputs(bb, [f"q #0: {OPT_TOKEN} #1: {OPT_TOKEN} x", f"r #0: {OPT_TOKEN} #1: {OPT_TOKEN} #2: {OPT_TOKEN} y"])
    n = torch.tensor([2, 3])
    o = head.readout(bb, inp, n)
    t = torch.zeros(2, 64); t[0, 1] = 1; t[1, 2] = 1
    batch = {"prim": torch.tensor([0, 0]), "n": n, "t_choice": t, "t_noul": torch.zeros(2), "t_score": torch.zeros(2, 10)}
    loss, _ = sft_loss(o, batch)
    loss.backward()
    for name in ("A.0.weight", "B.0.weight", "opt_embed"):
        g = dict(head.named_parameters())[name].grad
        assert g is not None and g.abs().sum() > 0, name
    assert bb.emb.weight.grad is not None                              # the toy table is trainable; real one is frozen


def test_count_mismatch_is_caught():
    bb = ToyBB(); head = OptHead(16, rank=8, init="zero").attach(bb)
    inp = _inputs(bb, [f"q #0: {OPT_TOKEN} x"])
    with pytest.raises(AssertionError):
        head.readout(bb, inp, torch.tensor([2]))


def test_real_qwen2_tokenizer():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2-Audio-7B-Instruct")
    except Exception as e:  # no cache / no network on this node
        pytest.skip(f"tokenizer unavailable: {e}")
    tid = add_opt_token(tok)
    a = tok.encode("Pick one.\n#12: a cafe", add_special_tokens=False)
    b = tok.encode("Pick one.\n#12: [OPT]", add_special_tokens=False)
    assert b[-1] == tid and b.count(tid) == 1
    # index binding: the "#12:" label tokenizes the same on both sides
    k = 0
    while a[k] == b[k]:
        k += 1
    assert tok.decode(a[:k]).startswith("Pick one.\n#12:"), tok.decode(a[:k])
    from transformers import AutoConfig
    assert tid < AutoConfig.from_pretrained("Qwen/Qwen2-Audio-7B-Instruct").text_config.vocab_size


def test_tied_init_gives_gradient_to_both_maps():
    torch.manual_seed(0)
    bb = ToyBB(); head = OptHead(16, rank=8, init="tied", init_scale=0.1).attach(bb)
    assert torch.allclose(head.A[0].weight, 0.1 * head.B[0].weight)
    inp = _inputs(bb, [f"q #0: {OPT_TOKEN} #1: {OPT_TOKEN} #2: {OPT_TOKEN} x"])
    o = head.readout(bb, inp, torch.tensor([3]))
    z = o["choice"][0, :3]
    assert z.abs().sum() > 0 and not torch.allclose(z, z[0].expand(3))  # options start with different scores
    torch.log_softmax(z, 0)[1].backward()
    assert head.A[0].weight.grad.abs().sum() > 0 and head.B[0].weight.grad.abs().sum() > 0


def test_zero_init_only_A_gets_gradient():
    torch.manual_seed(0)
    bb = ToyBB(); head = OptHead(16, rank=8, init="zero").attach(bb)
    inp = _inputs(bb, [f"q #0: {OPT_TOKEN} #1: {OPT_TOKEN} #2: {OPT_TOKEN} x"])
    z = head.readout(bb, inp, torch.tensor([3]))["choice"][0, :3]
    torch.log_softmax(z, 0)[1].backward()
    assert head.A[0].weight.grad.abs().sum() > 0 and head.B[0].weight.grad.abs().sum() == 0


def test_rank0_no_maps_scaled_dot_product():
    """rank 0 (the released Qwen2-Audio model): no A/B, z_k = q'.o_k' * exp(s) / sqrt(d); s and opt_embed train."""
    torch.manual_seed(0)
    bb = ToyBB(); head = OptHead(16, rank=0).attach(bb)
    assert not hasattr(head, "A") and set(dict(head.named_parameters())) == {"log_scale", "opt_embed"}
    q, O = torch.randn(2, 16), torch.randn(2, 3, 16)
    with torch.no_grad():
        head.log_scale.fill_(0.7)
    want = torch.einsum("bd,bwd->bw", q, O) * math.exp(0.7) / math.sqrt(16)
    assert torch.allclose(head.logits(q, O), want, atol=1e-5)
    inp = _inputs(bb, [f"q #0: {OPT_TOKEN} #1: {OPT_TOKEN} x", f"r #0: {OPT_TOKEN} #1: {OPT_TOKEN} #2: {OPT_TOKEN} y"])
    n = torch.tensor([2, 3])
    t = torch.zeros(2, 64); t[0, 1] = 1; t[1, 2] = 1
    batch = {"prim": torch.tensor([0, 0]), "n": n, "t_choice": t, "t_noul": torch.zeros(2), "t_score": torch.zeros(2, 10)}
    loss, _ = sft_loss(head.readout(bb, inp, n), batch)
    loss.backward()
    for name in ("log_scale", "opt_embed"):
        g = dict(head.named_parameters())[name].grad
        assert g is not None and g.abs().sum() > 0, name


def test_optio_rank_from_configs():
    from optio.model import optio_rank
    assert optio_rank({"opt_map": "none", "opt_rank": 512}) == 0      # research config of the Qwen2 release run
    assert optio_rank({"opt_map": "shared", "opt_rank": 64}) == 64
    assert optio_rank({}) == 0
