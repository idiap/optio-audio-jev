# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Training: supervised fine-tuning (SFT) and RLCD, with exact checkpoint / resume.

    optio-train --config configs/paper/qwen2-audio/optio_original_sft.yaml [--set key=value ...]

The config is YAML with the keys of DEFAULTS below. Strings may use environment variables ($OPTIO_DATA,
$OPTIO_RUNS, ...), expanded when the config is read. "train" is a manifest path or a list of
{path, weight} for a mixture; "val", "test" and "monitor" are a manifest path or {name: path}.

Checkpoint selection uses the mean over validation sets of each one's main metric (accuracy for Choice and
yes/no, 100 x Pearson for Score). "monitor" sets are evaluated at every validation step and logged only.

Resume: all data randomness is a function of (seed, epoch, index); the sampler position, optimizer, scheduler
and RNG states are checkpointed, so an interrupted run that is restarted with the same command follows the
same trajectory (up to GPU nondeterminism). On SIGUSR1 or SIGTERM the run checkpoints and exits with code 99:
a Slurm script can requeue itself on that code (recipes/slurm/train.sbatch).

Fine-tuning a released model: set init_from to an export (a Hub id such as idiap/Optio-Qwen2-Audio-7B, or a local
folder) or to a training run. Backbone, readout and prompt settings are taken from it.
"""
import argparse
import json
import math
import os
import random
import re
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Sampler

from .backbone import BACKBONES
from .dataset import DecisionDataset, MixtureDataset, collate_targets
from .evaluate import main_metric, metrics_from_rows, run_eval
from .losses import sft_loss
from .model import (load_config, load_trainable_state, load_weights, make_head, prompt_cfg, readout_name, resolve,
                    setup_trainable, trainable_state)
from .readouts import MAX_CHOICE
from .rlcd import rlcd_loss

REQUEUE_EXIT = 99
DEFAULTS = dict(
    backbone="qwen2-audio",      # qwen2-audio | qwen3-omni
    model_id=None,               # Hugging Face checkpoint of the backbone (None: the backbone's public model)
    train=None, val=None, test=None, out=None,
    monitor=None, monitor_limit=None,
    mode="lora",                 # head | lora | full
    readout="optio",             # optio | jev (the Jev decision head of Qwen-Audio-Jev, baseline)
    opt_rank=0,                  # Optio: width r of the optional maps A, B (0 = no maps)
    opt_init="tied",             # Optio: tied (A = opt_init_scale * B) | zero (A = 0)
    opt_init_scale=0.1,
    opt_layout="inline",         # Optio: inline | grouped (optio/prompts.py)
    backbone_anchor=0.0,         # decoupled L2-SP: theta <- theta - lr * lambda * (theta - theta_0) on backbone weights
    backbone_anchor_every=10,    # apply the pull every k steps (strength k * lr * lambda); theta_0 lives in CPU memory
    calib_examples=256,          # training examples used to standardize the readout's input states
    optim="adamw",               # adamw | adamw_sr (bf16 weights and moments, stochastic rounding: full FT on one GPU)
    train_encoder=False, train_adaptor=True,
    lora_r=16, lora_alpha=32, lora_dropout=0.05,
    lr=1e-4, head_lr=1e-3, weight_decay=0.0, warmup=100, max_steps=2000,
    batch_size=8, grad_accum=1, max_grad_norm=1.0, grad_ckpt=True,
    lambda_cdf=0.25, lambda_mean=0.10,
    objective="sft",             # sft | rlcd
    init_weights=None,           # start from these trainable weights (e.g. the SFT run's best_weights.pt, for RLCD)
    init_from=None,              # start from a released model or a run (Hub id, export folder or run folder)
    rl_M=32, rl_eps=0.05, rl_lambda=0.25, rl_soft=False,
    eval_every=500, val_limit=None, save_every=250,
    # training-time Choice augmentation (the paper's improved recipe)
    choice_offq=None, choice_offq_p=0.0, choice_offq_max=4,   # off-question distractors: JSON {dataset: [labels]}
    choice_paraphrases=None, choice_paraphrases_p=0.0,        # option paraphrases: JSON {label: [paraphrases]}
    keep_resume_ckpt=False,      # keep <out>/last once the run is done (otherwise deleted: ~43 GB for Qwen2-Audio full FT)
    num_workers=4, seed=0, limit_train=None, limit_test=None,
)


# --------------------------------------------------------------------------- config
def _expand(obj):
    if isinstance(obj, str):
        s = os.path.expandvars(obj)
        m = re.search(r"\$\{?(\w+)", s)
        if m:
            raise SystemExit(f"config: environment variable {m.group(1)} is not set (in {obj!r})")
        return s
    if isinstance(obj, list):
        return [_expand(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    return obj


def parse_cfg(argv=None):
    ap = argparse.ArgumentParser(description="Train an Optio (or Jev head) decision model.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="override: key=value (value parsed as YAML)")
    a = ap.parse_args(argv)
    cfg = dict(DEFAULTS)
    user = yaml.safe_load(open(a.config)) or {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        user[k] = yaml.safe_load(v)
    unknown = sorted(set(user) - set(DEFAULTS))
    if unknown:
        raise SystemExit(f"unknown config keys: {unknown}")
    cfg.update(user)
    for k, d in DEFAULTS.items():  # YAML reads "1e-5" as a string; cast to the default's type
        if isinstance(d, float) and isinstance(cfg[k], (str, int)):
            cfg[k] = float(cfg[k])
        elif isinstance(d, int) and not isinstance(d, bool) and isinstance(cfg[k], str):
            cfg[k] = int(float(cfg[k]))
    cfg = _expand(cfg)
    cfg["readout"] = readout_name(cfg)
    assert cfg["objective"] in ("sft", "rlcd"), cfg["objective"]
    assert not (cfg["init_from"] and cfg["init_weights"]), "use init_from or init_weights, not both"
    if cfg["init_from"]:
        adopt_init(cfg)
    cfg["model_id"] = cfg["model_id"] or BACKBONES[cfg["backbone"]].default_model_id
    for k in ("train", "out"):
        if not cfg[k]:
            raise SystemExit(f"config: {k!r} is required")
    return cfg


def adopt_init(cfg):
    """Fine-tuning from a released model or a run: take its backbone, readout and prompt settings."""
    given = str(cfg["init_from"])
    src = resolve(given)
    scfg = load_config(src)
    cfg["init_from"] = str(src)
    for k in ("backbone", "readout", "opt_rank", "opt_layout"):
        if k in scfg:
            cfg[k] = readout_name(scfg) if k == "readout" else scfg[k]
    if scfg.get("weights") == "full":       # export with fine-tuned backbone weights: they are the new base
        # a Hub id stays a Hub id (not the local download folder), so that exports of this run can be shared
        cfg["model_id"] = str(src) if Path(given).expanduser().exists() else given
    else:                                   # LoRA export or run: same base model, same trainable layout
        cfg["model_id"] = scfg["model_id"]
        if scfg.get("weights") == "lora" or scfg.get("mode") == "lora":
            if cfg["mode"] != "lora":
                raise SystemExit("init_from a LoRA model needs mode: lora")
            for k in ("lora_r", "lora_alpha", "train_encoder"):
                if k in scfg:
                    cfg[k] = scfg[k]
        elif scfg.get("mode") != cfg["mode"]:
            raise SystemExit(f"init_from a {scfg.get('mode')} run needs mode: {scfg.get('mode')}")


# --------------------------------------------------------------------------- sampler and state
class ResumableSampler(Sampler):
    """Seeded per-epoch order (a permutation, or a mixture's weighted index list); can start mid-epoch."""

    def __init__(self, n, seed, epoch_indices=None):
        self.n, self.seed, self.epoch, self.start = n, seed, 0, 0
        self.epoch_indices = epoch_indices

    def _order(self):
        if self.epoch_indices is not None:
            return self.epoch_indices(self.epoch)
        return np.random.default_rng([self.seed, self.epoch]).permutation(self.n)

    def __iter__(self):
        return iter(self._order()[self.start:].tolist())

    def __len__(self):
        return len(self._order()) - self.start


def rng_state():
    return {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(s):
    random.setstate(s["py"]); np.random.set_state(s["np"]); torch.set_rng_state(s["torch"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def save_ckpt(path, bb, head, opt, sched, state):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    torch.save(trainable_state(bb, head), tmp / "weights.pt")
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng_state()}, tmp / "train_state.pt")
    (tmp / "state.json").write_text(json.dumps(state, indent=1))
    if path.exists():
        old = path.with_name(path.name + ".old")
        if old.exists():
            shutil.rmtree(old)
        path.rename(old)
    tmp.rename(path)


# --------------------------------------------------------------------------- anchoring
@torch.no_grad()
def pull_to_anchor(bb, anchor, opt, lam):
    """Decoupled L2-SP: theta <- theta - lr * lam * (theta - theta_0), lr = the parameter group's current lr.
    Like AdamW's decoupled weight decay, but towards the starting weights instead of 0. bf16 weights are written
    back with stochastic rounding (the pull is far below bf16 resolution). Returns ||theta - theta_0|| / ||theta_0||."""
    from .optim import stochastic_round_to_bf16
    lr_of = {id(p): g["lr"] for g in opt.param_groups for p in g["params"]}
    d2 = n2 = 0.0
    for n, p in bb.named_parameters():
        if n not in anchor:
            continue
        rate = lr_of[id(p)] * lam
        assert rate < 1, f"backbone_anchor too strong: lr * lambda * k = {rate}"
        p0 = anchor[n].to(p.device, non_blocking=True).float()
        x = p.float()
        diff = x - p0
        d2 += float((diff ** 2).sum()); n2 += float((p0 ** 2).sum())
        x.sub_(diff, alpha=rate)
        p.copy_(stochastic_round_to_bf16(x) if p.dtype == torch.bfloat16 else x)
    return (d2 / max(n2, 1e-30)) ** 0.5


def persist_anchor(anchor, path, resumed):
    """LoRA's theta_0 is its random initialization, rebuilt from the seed at every start: saved once, so that a
    resumed run pulls towards exactly the same point."""
    if path.exists():
        saved = torch.load(path, map_location="cpu")
        assert saved.keys() == anchor.keys(), "saved backbone anchor has different tensors"
        return {n: v.pin_memory() if torch.cuda.is_available() else v for n, v in saved.items()}
    if resumed:
        print(f"backbone_anchor: WARNING resuming without {path.name}: using the anchor rebuilt from the seed")
    torch.save(anchor, path)
    return anchor


# --------------------------------------------------------------------------- schedule
class WarmupCosine:
    """Linear warmup + cosine decay to 0."""

    def __init__(self, opt, warmup, total):
        self.opt, self.f, self.step_n = opt, lr_lambda(warmup, total), 0
        self.base = [float(g["lr"]) for g in opt.param_groups]
        self._apply()

    def _apply(self):
        for g, b in zip(self.opt.param_groups, self.base):
            v = b * self.f(self.step_n)
            if torch.is_tensor(g["lr"]):
                g["lr"].fill_(v)
            else:
                g["lr"] = v

    def step(self):
        self.step_n += 1
        self._apply()

    def get_last_lr(self):
        return [float(g["lr"]) for g in self.opt.param_groups]

    def state_dict(self):
        return {"step_n": self.step_n, "base": self.base}

    def load_state_dict(self, sd):
        self.step_n, self.base = sd["step_n"], sd["base"]
        self._apply()


def lr_lambda(warmup, total):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))
    return f


# --------------------------------------------------------------------------- main
def main(argv=None):
    cfg = parse_cfg(argv)
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    stop = {"flag": False}
    signal.signal(signal.SIGUSR1, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"]); random.seed(cfg["seed"])
    dev = torch.device("cuda")
    bb = BACKBONES[cfg["backbone"]](cfg["model_id"]).to(dev)
    head = make_head(cfg, bb, dev)
    setup_trainable(cfg, bb, head)
    prompt = prompt_cfg(cfg)
    # theta_0 for backbone_anchor: the trainable weights before any resume or warm start
    bb_anchor = None
    if cfg["backbone_anchor"] > 0:
        bb_anchor = {n: p.detach().to("cpu", copy=True) for n, p in bb.named_parameters() if p.requires_grad}
        if torch.cuda.is_available():
            bb_anchor = {n: v.pin_memory() for n, v in bb_anchor.items()}
        print(f"backbone_anchor: {sum(v.numel() for v in bb_anchor.values()) / 1e9:.2f}B parameters anchored",
              flush=True)
        if cfg["mode"] == "lora":
            bb_anchor = persist_anchor(bb_anchor, out / "backbone_anchor.pt",
                                       resumed=(out / "last" / "state.json").exists())

    def load_list(p):
        return [line.strip() for line in open(p) if line.strip()] if p else None

    proto = dict(prompt=prompt,
                 offq=json.load(open(cfg["choice_offq"])) if cfg["choice_offq"] else None,
                 offq_p=cfg["choice_offq_p"], offq_max=cfg["choice_offq_max"],
                 para_aug=json.load(open(cfg["choice_paraphrases"])) if cfg["choice_paraphrases"] else None,
                 para_aug_p=cfg["choice_paraphrases_p"])
    if isinstance(cfg["train"], list):
        train_ds = MixtureDataset([(t["path"], t.get("weight", 1.0)) for t in cfg["train"]],
                                  seed=cfg["seed"], limit=cfg["limit_train"], **proto)
        sampler = ResumableSampler(len(train_ds), cfg["seed"], train_ds.epoch_indices)
    else:
        train_ds = DecisionDataset(cfg["train"], permute=True, seed=cfg["seed"], limit=cfg["limit_train"], **proto)
        sampler = ResumableSampler(len(train_ds), cfg["seed"])
    if cfg["readout"] == "jev":
        big = [r["id"] for r in train_ds.rows if r["primitive"] == "choice" and len(r["candidates"]) > MAX_CHOICE]
        assert not big, f"the Jev head has {MAX_CHOICE} Choice rows; {len(big)} questions have more options"

    def as_dict(v):
        return (v if isinstance(v, dict) else {"main": v}) if v else {}
    val_sets, test_sets, monitor_sets = as_dict(cfg["val"]), as_dict(cfg["test"]), as_dict(cfg["monitor"])

    params_bb = [p for p in bb.parameters() if p.requires_grad]
    groups = [{"params": list(head.parameters()), "lr": cfg["head_lr"], "weight_decay": 0.0}]
    if params_bb:
        groups.append({"params": params_bb, "lr": cfg["lr"], "weight_decay": cfg["weight_decay"]})
    if cfg["optim"] == "adamw_sr":
        from .optim import AdamWSR
        opt = AdamWSR(groups, betas=(0.9, 0.999), eps=1e-8)
    else:
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    sched = WarmupCosine(opt, cfg["warmup"], cfg["max_steps"])

    state = {"step": 0, "epoch": 0, "pos": 0, "best": None, "best_step": None, "history": []}
    last = out / "last"
    if (last / "state.json").exists():
        state = json.loads((last / "state.json").read_text())
        load_trainable_state(bb, head, torch.load(last / "weights.pt", map_location="cpu"))
        ts = torch.load(last / "train_state.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(ts["opt"]); sched.load_state_dict(ts["sched"]); set_rng_state(ts["rng"])
        print(f"resumed from step {state['step']} (epoch {state['epoch']}, pos {state['pos']})", flush=True)
    else:
        (out / "config.json").write_text(json.dumps(cfg, indent=1))

    def make_loader():
        sampler.epoch, sampler.start = state["epoch"], state["pos"]
        train_ds.set_epoch(state["epoch"])
        return iter(DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=sampler, collate_fn=lambda x: x,
                               num_workers=cfg["num_workers"], drop_last=True, persistent_workers=False,
                               prefetch_factor=4 if cfg["num_workers"] else None))

    def run_sets(sets, prefix, limit, stoppable=False):
        res = {}
        for name, path in sets.items():
            if stoppable and stop["flag"]:
                print(f"signal received: skipping {prefix} {name} and the rest", flush=True)
                break
            suffix = "" if name == "main" else f"_{name}"
            res[name] = run_eval(bb, head, path, out / f"{prefix}{suffix}.jsonl", prompt,
                                 batch_size=cfg["batch_size"], limit=limit)
        return res

    def evaluate_and_select():
        if not val_sets:
            torch.save(trainable_state(bb, head), out / "best_weights.pt")  # no validation: keep the latest
            state["best_step"] = state["step"]
            return
        res = run_sets(val_sets, f"val_step{state['step']}", cfg["val_limit"])
        m = float(np.mean([main_metric(r) for r in res.values()]))
        res = res["main"] if list(res) == ["main"] else res
        mon = run_sets(monitor_sets, f"monitor_step{state['step']}", cfg["monitor_limit"], stoppable=True)
        state["history"].append({"step": state["step"], "select": m, "res": res, "monitor": mon})
        if mon:
            print(f"[monitor] step {state['step']} (not used for selection): "
                  + " ".join(f"{k} {main_metric(v):.2f}" for k, v in mon.items()), flush=True)
        print(f"[val] step {state['step']}: select {m:.2f} {res}", flush=True)
        if state["best"] is None or m > state["best"]:
            state["best"], state["best_step"] = m, state["step"]
            torch.save(trainable_state(bb, head), out / "best_weights.pt")
        bb.train(); head.train()

    init = cfg["init_weights"] or cfg["init_from"]
    if state["step"] == 0 and init:
        # warm start (RLCD from SFT, fine-tuning a released model): weights and readout standardization
        sd = torch.load(init, map_location="cpu") if cfg["init_weights"] else load_weights(Path(init))
        load_trainable_state(bb, head, sd)
        print(f"initialized from {init}", flush=True)
    elif state["step"] == 0:
        # standardization statistics from the backbone at initialization, on a fixed subset of training examples
        rng = np.random.default_rng([cfg["seed"], 12345])
        idx = rng.choice(len(train_ds), min(cfg["calib_examples"], len(train_ds)), replace=False)
        bb.eval()
        samples = []
        with torch.no_grad():
            for i in range(0, len(idx), cfg["batch_size"]):
                exs = [train_ds[int(j)] for j in idx[i:i + cfg["batch_size"]]]
                samples.append(head.calib_sample(bb, bb.collate(exs).to(dev)))
        head.calibrate(samples)
        print(f"standardized readout inputs on {len(idx)} training examples", flush=True)
    bb.drop_unembed()

    loader = make_loader() if state["step"] < cfg["max_steps"] else None
    bb.train(); head.train()
    t0, logs_acc = time.time(), []
    while state["step"] < cfg["max_steps"]:
        opt.zero_grad(set_to_none=True)
        for _ in range(cfg["grad_accum"]):
            try:
                exs = next(loader)
            except StopIteration:
                state["epoch"] += 1; state["pos"] = 0
                loader = make_loader()
                exs = next(loader)
            state["pos"] += len(exs)
            tgt = collate_targets(exs)
            inputs = bb.collate(exs).to(dev)
            o = head.readout(bb, inputs, tgt["n"].to(dev), tgt["prim"])
            batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in tgt.items()}
            if cfg["objective"] == "rlcd":
                loss, _ = rlcd_loss(o, batch, cfg["rl_M"], cfg["rl_eps"], cfg["rl_lambda"], soft=cfg["rl_soft"])
            else:
                loss, _ = sft_loss(o, batch, cfg["lambda_cdf"], cfg["lambda_mean"])
            (loss / cfg["grad_accum"]).backward()
            logs_acc.append(loss.item())
        gn = torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], cfg["max_grad_norm"])
        opt.step(); sched.step()
        state["step"] += 1
        s = state["step"]
        if bb_anchor is not None and s % cfg["backbone_anchor_every"] == 0:
            rel = pull_to_anchor(bb, bb_anchor, opt, cfg["backbone_anchor"] * cfg["backbone_anchor_every"])
            if s % 100 == 0:
                print(f"step {s} backbone drift ||theta - theta_0|| / ||theta_0|| = {rel:.3e}", flush=True)
        if s % 10 == 0 or s == 1:
            el = time.time() - t0
            print(f"step {s} loss {np.mean(logs_acc):.4f} gnorm {gn:.3f} lr {sched.get_last_lr()[-1]:.2e} "
                  f"{el / len(logs_acc):.2f}s/it epoch {state['epoch']}", flush=True)
            logs_acc, t0 = [], time.time()
        if s % cfg["eval_every"] == 0 or s == cfg["max_steps"]:
            evaluate_and_select()
            save_ckpt(last, bb, head, opt, sched, state)
        elif s % cfg["save_every"] == 0:
            save_ckpt(last, bb, head, opt, sched, state)
        if stop["flag"]:
            save_ckpt(last, bb, head, opt, sched, state)
            print(f"signal received: checkpointed at step {s}, exiting for requeue", flush=True)
            sys.exit(REQUEUE_EXIT)

    # final test with the selected checkpoint; resumable per test set
    if test_sets and not (out / "test_results.json").exists():
        if (out / "best_weights.pt").exists():
            load_trainable_state(bb, head, torch.load(out / "best_weights.pt", map_location="cpu"))
        res = {}
        for name, path in test_sets.items():
            f = out / ("test_predictions.jsonl" if name == "main" else f"test_predictions_{name}.jsonl")
            if f.exists():
                rows = [json.loads(line) for line in open(f)]
                res[name] = metrics_from_rows(rows); res[name]["n"] = len(rows)
                continue
            if stop["flag"]:
                print("signal received during test: exiting for requeue", flush=True)
                sys.exit(REQUEUE_EXIT)
            res[name] = run_eval(bb, head, path, f, prompt, batch_size=cfg["batch_size"], limit=cfg["limit_test"])
        res = res["main"] if list(res) == ["main"] else res
        res["best_step"] = state["best_step"]
        (out / "test_results.json").write_text(json.dumps(res, indent=1))
        print(f"[test] {res}", flush=True)
    (out / "DONE").touch()
    if not cfg["keep_resume_ckpt"]:
        for d in ("last", "last.old"):
            shutil.rmtree(out / d, ignore_errors=True)


if __name__ == "__main__":
    main()
