# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

import torch

from optio.train import persist_anchor


def _lora_init(seed):
    from peft import LoraConfig, inject_adapter_in_model
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Linear(16, 16))
    inject_adapter_in_model(LoraConfig(r=4, lora_alpha=8, target_modules=["0", "1"]), m)
    return {n: p.detach().clone() for n, p in m.named_parameters() if "lora_" in n}


def test_lora_init_is_seed_deterministic():
    a, b = _lora_init(0), _lora_init(0)
    assert a.keys() == b.keys() and len(a) == 4
    assert all(torch.equal(a[n], b[n]) for n in a)
    assert any(not torch.equal(a[n], _lora_init(1)[n]) for n in a)


def test_persist_saves_then_reuses(tmp_path):
    path = tmp_path / "backbone_anchor.pt"
    a = _lora_init(0)
    out = persist_anchor(a, path, resumed=False)
    assert path.exists() and all(torch.equal(out[n], a[n]) for n in a)
    # a restart whose rebuild differed (e.g. other RNG use) must still get the saved anchor
    b = {n: v + 1.0 for n, v in a.items()}
    out2 = persist_anchor(b, path, resumed=True)
    assert all(torch.equal(out2[n], a[n]) for n in a)
