<!--
SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
SPDX-License-Identifier: Apache-2.0
-->

# Training from a base model

This guide trains Optio on a base audio LLM that has never seen Optio, which is how the released models were made.
To adapt a released model to your data instead, which is faster and needs less data, see [Fine-tuning](finetuning.md).

- [How training works](#how-training-works)
- [Quick start](#quick-start)
- [Stage 1: supervised fine-tuning (SFT)](#stage-1-supervised-fine-tuning-sft)
- [Stage 2: RLCD, for calibrated probabilities](#stage-2-rlcd-for-calibrated-probabilities)
- [Settings that matter](#settings-that-matter)
- [Compute](#compute)
- [The Jev head baseline](#the-jev-head-baseline)
- [Other base models](#other-base-models)

## How training works

Training adds two things to a base audio LLM (Qwen2-Audio-7B-Instruct or Qwen3-Omni-30B-A3B-Instruct):

- a new special token, `[OPT]`, written after every option in the prompt, with a learned embedding;
- the **Optio readout**: it compares the model's state at the answer position (its decision) with its state at each `[OPT]` token (each option), and turns the matches into probabilities.
  Optionally, two small learned maps of rank *r* project both states first (`opt_rank`; 0 = no maps).

The backbone is fine-tuned together with the readout (all weights, or LoRA adapters), and the language-model head is left untouched, so the model can still generate text.
Training has two stages:

1.
   **SFT**: supervised fine-tuning on decision questions (choice, yes / no and score) from many datasets at once;
2.
   **RLCD** (reinforcement learning for calibrated decisions): a short second stage that rewards well-calibrated probabilities, starting from the best SFT checkpoint.

## Quick start

[`configs/finetune/from_base_lora.yaml`](../configs/finetune/from_base_lora.yaml) trains Optio from a base model on your own manifests (format: [Fine-tuning, step 1](finetuning.md#1-write-your-data-as-manifests)), with LoRA:

```yaml
backbone: qwen2-audio            # or qwen3-omni
train: $OPTIO_DATA/mydata/train.jsonl
val: {mydata: $OPTIO_DATA/mydata/val.jsonl}
test: {mydata: $OPTIO_DATA/mydata/test.jsonl}
out: $OPTIO_RUNS/scratch/qwen2-audio_mydata
mode: lora
readout: optio
lr: 1.0e-4
head_lr: 1.0e-4
max_steps: 4000
```

```bash
optio-train --config configs/finetune/from_base_lora.yaml
```

To train the released models' recipe on the paper's eleven datasets (15 tasks), prepare the [datasets](datasets.md) and run the configurations in [`configs/paper/`](../configs/paper) (see [Reproducing the paper](reproducing.md)).

## Stage 1: supervised fine-tuning (SFT)

Each question is trained with the loss of its type:

| type | loss |
| --- | --- |
| choice | cross-entropy over the options (soft targets allowed) |
| yes / no | binary cross-entropy (soft targets allowed) |
| score | cross-entropy over the levels, plus a distance between the predicted and target cumulative distributions (`lambda_cdf`) and a Smooth-L1 term on the expected level (`lambda_mean`) |

Score targets on a continuous scale (e.g. a MOS of 3.4) become a two-level target that keeps the mean.

Before the first step, the readout's input states are standardized with per-dimension means and standard deviations measured once on `calib_examples` training questions.

The best checkpoint is the one with the highest mean validation score (accuracy for choice and yes / no, 100 × Pearson for score).
`monitor` sets are evaluated at every validation step and logged, but never used for selection; the paper monitors MMAU, MMSU and MMAR this way.

## Stage 2: RLCD, for calibrated probabilities

RLCD continues from the SFT weights with a different objective: for each question it samples 32 answers from the model's own probabilities (with a little exploration), rewards each one with a proper scoring rule (Brier score plus the ranked probability score for ratings), and raises the probability of answers that scored above the average.
Proper scoring rules are best when the probabilities match how often the answers are right.
In the paper, RLCD lowered the calibration error of choice answers at about the same accuracy; on yes / no sets whose labels are annotator agreement (Clotho-AQA), its 0 / 1 outcomes made the model over-confident.

```yaml
objective: rlcd
init_weights: $OPTIO_RUNS/qwen2-audio/optio_improved_sft/best_weights.pt
rl_M: 32          # sampled answers per question
rl_eps: 0.05      # exploration: mix of the model's distribution and a uniform one
rl_lambda: 0.25   # weight of the ranked probability score for ratings
lr: 3.0e-7        # much lower than in SFT
max_steps: 3000
```

In the paper RLCD runs without the SFT augmentations (`choice_offq`, `choice_paraphrases`).
The details are in [`optio/rlcd.py`](../optio/rlcd.py) and Section 3.3 of the [paper](https://arxiv.org/abs/2612.04027).

## Settings that matter

These are the settings of the released models (`configs/paper/*/optio_improved_*.yaml`) and what the paper found:

| setting | Qwen2-Audio-7B | Qwen3-Omni-30B-A3B | why |
| --- | --- | --- | --- |
| `mode` | `full` (`train_encoder: true`, `optim: adamw_sr`) | `lora` (rank 16, attention layers) | full fine-tuning of the 30B model does not fit one GPU |
| `backbone_anchor` | 300 (`backbone_anchor_every: 10`) | 30 (`backbone_anchor_every: 1`) | pulls the backbone back toward its starting weights; without it, the backbone forgets (held-out benchmarks and text generation drop) |
| `opt_rank` | 0 (no maps) | 64 | the optional maps give the readout capacity of its own; the paper's rank study (appendix) chose these values. With *r* = 512, Qwen2-Audio lost its text-generation gains (LibriSpeech WER 9.00, against 4.39 without maps) |
| `lr` / `head_lr` (SFT) | 3e-6 / 1e-4 | 1e-4 / 1e-4 | |
| `max_steps` (SFT / RLCD) | 12,000 / 3,000 | 12,000 / 3,000 | |
| batch | 8 | 4 × 2 (`grad_accum`) | |
| augmentation (SFT) | off-question distractors and option paraphrases, each in half of the choice questions | same | the model follows the question more often and depends less on the wording of the options |

`optim: adamw_sr` keeps the weights and the optimizer moments in bf16 with stochastic rounding, which is what lets full fine-tuning of Qwen2-Audio-7B fit on one 80 GB GPU.

**The training mixture.**
The paper trains on all eleven datasets (15 tasks) at once, with a sampling weight per manifest (`train:` list) chosen so that small datasets are not drowned out by large ones.
Copy the `train`, `val` and `test` blocks of a paper config to start from the same mixture, and add your own manifests to it.

## Compute

Measured on one H100 80 GB with the paper's configurations:

| run | speed | training steps alone | wall time with validation and test |
| --- | --- | --- | --- |
| Qwen2-Audio-7B, full fine-tuning, SFT | 1.7 s / step | 12,000 steps ≈ 5.7 h | 8–9 h |
| Qwen2-Audio-7B, RLCD | 1.7 s / step | 3,000 steps ≈ 1.4 h | about 4 h |
| Qwen3-Omni-30B-A3B, LoRA, SFT | 1.5 s / step | 12,000 steps ≈ 5.1 h | about 15 h |
| Qwen3-Omni-30B-A3B, RLCD | 1.5 s / step | 3,000 steps ≈ 1.3 h | 7–8 h |

Validation (15 sets, up to 1,000 questions each) and the MMAU / MMSU / MMAR monitor take a large part of the wall time, most of all on Qwen3-Omni; raise `eval_every` or lower `val_limit` to save time.
Runs longer than your cluster's time limit can requeue themselves: [`recipes/slurm/train.sbatch`](../recipes/slurm/train.sbatch).

GPU memory: Qwen2-Audio-7B needs one 80 GB GPU for full fine-tuning, about 19 GB with LoRA; Qwen3-Omni-30B-A3B (LoRA) needs one 80 GB GPU, or two 48 GB GPUs with `OPTIO_DEVICE_MAP=balanced`.

## The Jev head baseline

`readout: jev` trains our reimplementation of the decision head of Qwen-Audio-Jev instead of Optio: one linear layer per question type on the state at the answer position, with 64 rows for choice (one per option position), 1 for yes / no and 10 for score (one per level).
It is the baseline of the paper.
It cannot take more than 64 options or 10 levels, and option positions beyond those seen in training never learn.
The `jev_*` configurations in `configs/paper/` train it with the same data and settings as Optio.

## Other base models

The two backbones are wrappers in [`optio/backbone.py`](../optio/backbone.py).
To train Optio on another audio LLM, write a wrapper with the same interface and add it to `BACKBONES`:

| member | what it does |
| --- | --- |
| `name`, `default_model_id` | backbone name used in configs, and its Hub id |
| `processor`, `model`, `d_model` | the Hugging Face processor and model, and the hidden size |
| `build_text(ex)` / `collate(exs)` | chat prompt for one question; a left-padded batch of model inputs |
| `states(inputs)` | the final-layer hidden states of every position |
| `forward(inputs)` | the state at the last prompt position (the answer position) |
| `lora_targets(train_encoder)`, `adaptor_modules()` | where LoRA goes; the audio adaptor, trained by default |
| `drop_unembed()`, `_unembed` | detach the LM head during training; keep its weights for text generation |
| `encode_prefix`, `suffix_inputs` | optional: the shared-prefix cache of the server |

Nothing in the readout depends on the backbone besides `d_model`, and `[OPT]` is added to any tokenizer.
