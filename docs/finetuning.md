<!--
SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
SPDX-License-Identifier: Apache-2.0
-->

# Fine-tuning on your own data

The released models already answer many audio questions.
Fine-tune one when your task is new to them (your own labels, sounds or recording conditions), when you need higher accuracy on one task, or when you need probabilities you can trust on that task.
This guide goes from your labelled audio to a model you can serve or share.

- [What you need](#what-you-need)
- [Try it in a few minutes](#try-it-in-a-few-minutes)
- [1. Write your data as manifests](#1-write-your-data-as-manifests)
- [2. Check the manifests](#2-check-the-manifests)
- [3. Choose a configuration](#3-choose-a-configuration)
- [4. Train](#4-train)
- [5. Evaluate](#5-evaluate)
- [6. Calibrating the probabilities](#6-calibrating-the-probabilities)
- [7. Export, use and share your model](#7-export-use-and-share-your-model)
- [Keeping the model's other skills](#keeping-the-models-other-skills)
- [Troubleshooting](#troubleshooting)

## What you need

- The `optio` package, installed from a clone of this repository (`pip install -e .`, see the [README](../README.md#%EF%B8%8F-installation)).
- One GPU: about 19 GB for Optio-Qwen2-Audio-7B (LoRA), 80 GB for Optio-Qwen3-Omni-30B-A3B.
  On smaller GPUs, lower `batch_size` and raise `grad_accum`.
- Labelled audio: clips and, for each clip, the question you want answered and its correct answer.
  Keep a validation set (for checkpoint selection and calibration) and a test set apart.

Fine-tuning trains LoRA adapters on the backbone together with the Optio readout, starting from the released model, so it keeps the model's prompt format and its ability to take any options.

## Try it in a few minutes

The repository includes a small synthetic dataset (pure and noisy tones of four pitch bands and five loudness levels) with one question of each type.
It runs the whole loop:

```bash
python examples/toy/make_toy_dataset.py examples/toy     # 400 / 60 / 60 clips, 3 questions each
optio-train --config examples/toy/finetune_toy.yaml       # 200 steps of LoRA, starting from Optio-Qwen2-Audio-7B
optio-eval runs/toy --manifest examples/toy/test.jsonl --out runs/toy/preds.jsonl
```

The 200 training steps take under two minutes on one H100 (about 0.47 s per step), plus loading the model.
On the 180 test questions, the fine-tuned model reaches:

| type | metric |
| --- | --- |
| choice (pitch band) | 100 % accuracy |
| yes / no (is there noise?) | 100 % accuracy |
| score (loudness, 5 levels) | Pearson 0.88, MAE 0.51 levels |

## 1. Write your data as manifests

A manifest is a [JSON Lines](https://jsonlines.org) file: one question per line.
Write one file per split (`train.jsonl`, `val.jsonl`, `test.jsonl`).

```json
{"id": "c1", "primitive": "choice", "audio": ["clips/c1.wav"], "question": "Which bird is singing?", "candidates": ["a robin", "a blackbird", "a wren"], "target": 1}
{"id": "n1", "primitive": "noul", "audio": ["clips/c1.wav"], "question": "Is there wind noise?", "target": 0.0}
{"id": "s1", "primitive": "score", "audio": ["clips/c1.wav"], "question": "How clear is the song?", "levels": 5, "score_range": [1, 5], "target": 4, "criteria": "0 = inaudible, 1 = faint, 2 = audible, 3 = clear, 4 = very clear"}
{"id": "v1", "primitive": "noul", "audio": ["spk/a.wav", "spk/b.wav"], "question": "Is the same person speaking in both recordings?", "target": 1.0}
```

| field | for | meaning |
| --- | --- | --- |
| `id` | all | a unique id |
| `primitive` | all | `choice`, `noul` (yes / no) or `score` (rating) |
| `audio` | all | list of audio files (usually one; two for comparisons such as speaker verification). Relative paths are relative to the manifest's folder. 16 kHz mono is best (`optio-prepare` writes 16 kHz mono FLAC); clips are cut at 30 s |
| `question` | all | the question, as you will ask it later |
| `candidates` | choice | the option texts, at least 2 |
| `target` | choice | index of the correct option, or a list of probabilities (a soft target, e.g. from several annotators) |
| `target` | noul | `1.0` = yes, `0.0` = no; values in between are soft targets (e.g. annotator agreement) |
| `true_meaning` | noul, optional | what *yes* means (the `criteria.true` of a request) |
| `levels` | score | number of levels K, 2 to 10 |
| `score_range` | score | `[lo, hi]`: the scale of `target`, e.g. `[1, 5]` for a MOS |
| `target` | score | the rating on that scale; continuous values are fine (e.g. a mean opinion score of 3.4) |
| `criteria` | score, optional | level labels, `"0 = bad, 1 = poor, ..., 4 = excellent"` |
| `dataset` | optional | dataset name (used to draw off-question distractors, see below) |
| `max_s` | optional | crop length in seconds (default and maximum: 30) |

Other fields are kept and ignored, so you can store your own metadata.

**Write the questions and options as you will ask them.**
The model learns from the exact texts.
For choice questions, the options are shuffled at every training step, so their order does not matter.

**From a CSV to a manifest.**
For example, with a `labels.csv` of `file,label`:

```python
import csv, json

options = ["a robin", "a blackbird", "a wren"]
with open("labels.csv") as f, open("train.jsonl", "w") as out:
    for i, row in enumerate(csv.DictReader(f)):
        out.write(json.dumps({"id": f"bird{i}", "primitive": "choice", "audio": [row["file"]],
                              "question": "Which bird is singing?", "candidates": options,
                              "target": options.index(row["label"])}) + "\n")
```

The full format, with every check, is in [`optio/data/manifest.py`](../optio/data/manifest.py).

## 2. Check the manifests

```bash
optio-check-manifest train.jsonl val.jsonl test.jsonl --audio
```

It reports the number of questions of each type per file and every malformed row (missing fields, a target out of range, a score with 1 level, ...); `--audio` also checks that every audio file exists and can be read.

## 3. Choose a configuration

Copy a starting point from [`configs/finetune/`](../configs/finetune) and set your paths:

| config | starts from | trains |
| --- | --- | --- |
| `qwen2-audio_lora.yaml` | Optio-Qwen2-Audio-7B | LoRA (rank 16) on the fine-tuned backbone + the readout |
| `qwen3-omni_lora.yaml` | Optio-Qwen3-Omni-30B-A3B | its LoRA adapters (rank 16) + the readout |
| `from_base_lora.yaml` | a base audio LLM, no Optio weights | see [Training from a base model](training.md) |

```yaml
init_from: idiap/Optio-Qwen2-Audio-7B        # the released model (Hub id or a local folder)
train: $OPTIO_DATA/mydata/train.jsonl
val: {mydata: $OPTIO_DATA/mydata/val.jsonl}
test: {mydata: $OPTIO_DATA/mydata/test.jsonl}
out: $OPTIO_RUNS/finetune/qwen2-audio_mydata
mode: lora
lr: 5.0e-5                # LoRA weights
head_lr: 1.0e-4           # the Optio readout
max_steps: 2000
batch_size: 8
eval_every: 500
choice_paraphrases: data/label_paraphrases.json   # optional augmentation, see below
choice_paraphrases_p: 0.5
```

Strings may use environment variables (`$OPTIO_DATA`, `$OPTIO_RUNS`, ...); an unset variable is an error.
Any key can be overridden on the command line: `optio-train --config my.yaml --set lr=2e-5 max_steps=4000`.
The main keys:

| key | default | meaning |
| --- | --- | --- |
| `init_from` | – | released model or run to start from; its backbone, readout and prompt settings are used |
| `train` | – | a manifest, or a mixture: a list of `{path, weight}` (see [Keeping the model's other skills](#keeping-the-models-other-skills)) |
| `val`, `test` | – | a manifest, or `{name: manifest}` for several |
| `out` | – | the run folder |
| `mode` | `lora` | `lora` (adapters), `full` (all backbone weights except the embeddings and the LM head; Qwen2-Audio fits one 80 GB GPU with `optim: adamw_sr`), `head` (readout only) |
| `lr`, `head_lr` | `1e-4`, `1e-3` | learning rates of the backbone (LoRA / full) and the readout |
| `lora_r`, `lora_alpha` | 16, 32 | LoRA rank and scale |
| `max_steps`, `warmup` | 2000, 100 | optimizer steps; linear warmup, then cosine decay |
| `batch_size`, `grad_accum` | 8, 1 | questions per step = `batch_size` × `grad_accum` |
| `eval_every`, `val_limit` | 500, all | validation every N steps (and at the end), on at most `val_limit` questions per set |
| `backbone_anchor` | 0 | pull the backbone weights back toward their starting point (see below) |
| `choice_paraphrases`, `choice_paraphrases_p` | –, 0 | replace option texts by paraphrases with this probability |
| `choice_offq`, `choice_offq_p` | –, 0 | add off-question distractor options with this probability |
| `seed` | 0 | all randomness (data order, augmentation, LoRA init) |

The full list, with comments, is `DEFAULTS` in [`optio/train.py`](../optio/train.py).

**Option paraphrases** (`choice_paraphrases`) make the answers depend less on the exact wording of the options: a JSON file `{option text: [paraphrases]}`, see [`data/label_paraphrases.json`](../data/label_paraphrases.json).
**Off-question distractors** (`choice_offq`) add options that are true of the clip but do not answer the question (e.g. "a human voice" to a question about emotion), so the model learns to follow the question: a JSON file `{dataset: [labels]}`, see [`data/offq_pool.json`](../data/offq_pool.json).
Both are part of the recipe of the released models.

## 4. Train

```bash
optio-train --config configs/finetune/qwen2-audio_mydata.yaml
```

The log shows the loss every 10 steps and a validation summary every `eval_every` steps:

```
step 190 loss 0.3503 gnorm 6.606 lr 3.80e-07 0.46s/it epoch 0
step 200 loss 0.5617 gnorm 33.940 lr 0.00e+00 0.48s/it epoch 0
[val] step 200: select 94.86 {'toy': {'choice': {'acc': 96.66666666666667, ...}, 'noul': {'acc': 100.0, ...}, 'score': {..., 'pearson': 0.8792771421170665, ...}, 'mean': 94.86479362612444, 'n': 180}}
```

(from the toy run above; `...` marks the other metrics, cut here).

`select` is the score used to keep the best checkpoint: the mean, over validation sets, of accuracy (choice, yes / no) or 100 × Pearson correlation (score).
The run folder then holds:

| file | content |
| --- | --- |
| `config.json` | the full configuration of the run |
| `best_weights.pt` | the trained weights of the best validation step |
| `val_step*.jsonl` | validation predictions at each evaluation |
| `test_results.json`, `test_predictions*.jsonl` | test metrics and predictions of the best checkpoint |
| `last/` | the resume checkpoint (deleted when the run ends, unless `keep_resume_ckpt: true`) |

**Interrupted runs resume exactly.**
Run the same command again: training continues from `last/` with the same data order and random state.
On `SIGUSR1` or `SIGTERM` the trainer saves a checkpoint and exits with code 99.
[`recipes/slurm/train.sbatch`](../recipes/slurm/train.sbatch) uses this to requeue itself before a Slurm time limit: `sbatch recipes/slurm/train.sbatch --config my.yaml` (adapt the partition and GPU lines to your cluster).

## 5. Evaluate

```bash
optio-eval $OPTIO_RUNS/finetune/qwen2-audio_mydata --manifest test.jsonl --out preds.jsonl
```

It writes one prediction per question to `preds.jsonl` and prints the metrics:

| type | metrics |
| --- | --- |
| choice | `acc` (%), `ece` (expected calibration error, %), `brier` |
| yes / no | `acc`, `eer` (equal error rate, %), `auc`, `fpr`, `fnr` (%), `ece`, `brier` |
| score | `mae`, `rmse` (on your scale), `norm_mae`, `norm_rmse` (divided by the scale's width), `pearson`, `spearman` |

When a manifest mixes question types, the metrics come per type (`{"choice": {...}, "noul": {...}, "score": {...}}`), with `mean`, the mean of their main metrics, which is also what selects the best checkpoint.

`optio-eval` takes a run folder, an exported folder or a Hub id, so it also evaluates the released models on your data, which is the baseline your fine-tuned model should beat.
Long test sets can be split over jobs with `--shard i --num-shards n` and merged with `optio-eval --merge preds_*.jsonl --out metrics.json`.

## 6. Calibrating the probabilities

After fine-tuning on one task, the probabilities are often over-confident: an answer given with probability 0.95 may be right only 85 % of the time.
`optio-calibrate` fixes this with temperature scaling: it fits one temperature per question type on your validation set and stores it with the model.

```bash
optio-calibrate $OPTIO_RUNS/finetune/qwen2-audio_mydata --manifest val.jsonl
```

On the toy run above, it prints:

```
choice  T = 0.719  (60 questions)  NLL 0.0653 -> 0.0619  ECE 2.51 % -> 3.42 %
noul    not calibrated  (60 questions): every validation answer is right and confident, so the fit only pushes the probabilities to 0 or 1; left uncalibrated (use a harder or larger validation set)
score   T = 1.603  (60 questions)  NLL 0.9183 -> 0.8604
wrote runs/toy/temperature.json
```

T > 1 softens over-confident probabilities (the ratings here), T < 1 sharpens under-confident ones (the choices).
The fit minimizes the negative log-likelihood (NLL); on a small validation set the calibration error (ECE) can move a little either way.
On the toy test set, the choice ECE goes from 2.92 % to 2.01 % and the rating MAE from 0.51 to 0.49.
The toy model answers every yes / no question right with near-certainty, so there is nothing to calibrate there, and `optio-calibrate` says so instead of storing a meaningless temperature.

- The answers never change, only the probabilities and the confidences.
- The temperatures are applied everywhere the model is loaded: `OptioModel`, `optio-eval`, `optio-serve`, `pipeline("decision")`, and the export (`optio-export` copies them).
  `optio-eval --no-temperature` shows the uncalibrated numbers.
- Use the validation set, never the test set.
  A few hundred questions per type are enough.
- Running it again refits from scratch.
  `--dry-run` prints the fit without writing anything.
- The released models ship without a temperature.
  They are calibrated with RLCD on all their tasks together, and one temperature per type, fitted on all those tasks, makes some of them worse; for one task, a temperature fitted on that task's validation data helps.

## 7. Export, use and share your model

```bash
optio-export $OPTIO_RUNS/finetune/qwen2-audio_mydata my-optio-model --name Optio-Birds
```

The folder has the same form as the released models: the readout (`readout.safetensors`, `readout_config.json`), the LoRA adapters (`adapter.safetensors`) and the files transformers needs (`config.json`, `optio_decision.py`).
Use it like a released model:

```python
from optio import OptioModel
model = OptioModel.from_pretrained("my-optio-model")
```

```bash
optio-serve my-optio-model --port 8000
```

A LoRA export stores the path or Hub id of the model it was trained from (`base_model` in `readout_config.json`).
When you fine-tune a released model, that is the released model's Hub id, which anyone can download.

**Share it on the Hugging Face Hub:**

```bash
hf upload your-name/Optio-Birds my-optio-model .
```

Then anyone can use it with `pipeline("decision", model="your-name/Optio-Birds", trust_remote_code=True)` after installing `optio`.
The [model cards](../model_cards) of the released models are a good template for yours; describe the data, the results and the limitations.

## Keeping the model's other skills

Fine-tuning on one task can make the model worse at the tasks it knew.
Two settings help:

- **Mix in some of the original training data.**
  `train` takes a list of manifests with sampling weights.
  After preparing some of the paper's datasets (see [Datasets](datasets.md)):

  ```yaml
  train:
    - {path: $OPTIO_DATA/mydata/train.jsonl, weight: 1.0}
    - {path: $OPTIO_DATA/cochlscene/train.jsonl, weight: 0.1}
    - {path: $OPTIO_DATA/clothoaqa/train.jsonl, weight: 0.2}
  val: {mydata: $OPTIO_DATA/mydata/val.jsonl, cochlscene: $OPTIO_DATA/cochlscene/val.jsonl}
  ```

  A weight is the share of a manifest used per epoch: 1.0 takes every example once, 0.1 a random tenth, 2.0 every example twice.
  Checkpoint selection averages the validation sets, so add one per task you want to keep.
- **Anchor the backbone** with `backbone_anchor`: every `backbone_anchor_every` steps (default 10) the weights are pulled back toward the starting point, which limits forgetting, including of free-text generation.
  The released models were trained with 300 (Qwen2-Audio, full fine-tuning) and 30 (Qwen3-Omni, LoRA).
  For short LoRA fine-tuning the default (0) is usually fine; check generation on a few examples with `model.generate` if you need it.

## Troubleshooting

| problem | what to do |
| --- | --- |
| `CUDA out of memory` | lower `batch_size` and raise `grad_accum` to keep the same questions per step |
| `unknown config keys: [...]` | a misspelled key; the valid keys are `DEFAULTS` in `optio/train.py` |
| `config: environment variable X is not set` | export it, or write the path directly |
| validation stays at chance | check the targets with `optio-check-manifest`; raise `max_steps` or `lr`; check that the question and options make the task clear |
| the model forgets other tasks | mix in other data and add validation sets for them (see above) |
| probabilities too extreme on your task | [calibrate](#6-calibrating-the-probabilities) |
| `init_from a LoRA model needs mode: lora` | Optio-Qwen3-Omni-30B-A3B is a LoRA model: keep `mode: lora` |
