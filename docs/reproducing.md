<!--
SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
SPDX-License-Identifier: Apache-2.0
-->

# Reproducing the paper

Everything in the [paper](https://arxiv.org/abs/2612.04027) can be reproduced with this repository: the data preparation, the 16 training runs, and every table and figure.
This guide lists what to run for each result and what to expect.

- [What it takes](#what-it-takes)
- [1. Set up](#1-set-up)
- [2. Prepare the data](#2-prepare-the-data)
- [3. Train the 16 models](#3-train-the-16-models)
- [4. Results, table by table](#4-results-table-by-table)
- [Expected results of the released models](#expected-results-of-the-released-models)
- [Seeds and run-to-run variation](#seeds-and-run-to-run-variation)

## What it takes

- **GPUs:** one 80 GB GPU per run (we used H100s).
  Qwen2-Audio-7B is fully fine-tuned on one GPU; Qwen3-Omni-30B-A3B is trained with LoRA.
- **Time:** about 140 GPU-hours for the 16 training runs (SFT about 8 h on Qwen2-Audio and 15 h on Qwen3-Omni, RLCD about 4 h and 7–8 h; see [Compute](training.md#compute)), plus a few hours per model for the stress tests and the held-out benchmarks.
- **Data:** the eleven training datasets and four evaluation sets of [Datasets](datasets.md).
  Some need a request to their authors (VoxCeleb1, MELD) or accepting terms (Common Voice, BVCC).
- **Storage:** a full fine-tuning run keeps its resume checkpoint (about 43 GB: the weights and the two Adam moments, all bf16) until it ends; the final `best_weights.pt` of a Qwen2-Audio run is about 14 GB.

## 1. Set up

```bash
git clone https://github.com/idiap/optio-audio-jev && cd optio-audio-jev
pip install -r requirements.txt   # the exact versions of the paper
pip install -e ".[data,generation]"
export OPTIO_DATA=/path/to/data OPTIO_RUNS=/path/to/runs
```

All configurations read their paths from `$OPTIO_DATA` and `$OPTIO_RUNS`.

## 2. Prepare the data

Follow [Datasets](datasets.md): download, then `optio-prepare <dataset>` for each training and evaluation set.
The splits and option texts are those of the paper.

## 3. Train the 16 models

The paper compares two readouts (Optio and the Jev head baseline), with two recipes (*original*: the recipe of Qwen-Audio-Jev with our backbone anchor; *improved*: plus off-question distractors and option paraphrases in SFT), on two backbones.
Each model is trained with SFT and then RLCD:

| | Qwen2-Audio-7B (full fine-tuning) | Qwen3-Omni-30B-A3B (LoRA) |
| --- | --- | --- |
| Optio, original | `qwen2-audio/optio_original_{sft,rlcd}` | `qwen3-omni/optio_original_{sft,rlcd}` |
| Optio, improved (released models) | `qwen2-audio/optio_improved_{sft,rlcd}` | `qwen3-omni/optio_improved_{sft,rlcd}` |
| Jev head, original | `qwen2-audio/jev_original_{sft,rlcd}` | `qwen3-omni/jev_original_{sft,rlcd}` |
| Jev head, improved | `qwen2-audio/jev_improved_{sft,rlcd}` | `qwen3-omni/jev_improved_{sft,rlcd}` |

(in `configs/paper/`, with `.yaml`).
Each file names, in its header, the paper run it reproduces.
An RLCD run starts from the `best_weights.pt` of the SFT run of the same name, so run SFT first:

```bash
for bb in qwen2-audio qwen3-omni; do
  for m in optio_original optio_improved jev_original jev_improved; do
    optio-train --config configs/paper/$bb/${m}_sft.yaml
    optio-train --config configs/paper/$bb/${m}_rlcd.yaml
  done
done
```

On a Slurm cluster, submit each run with [`recipes/slurm/train.sbatch`](../recipes/slurm/train.sbatch), which requeues itself before the time limit and resumes exactly; chain RLCD after its SFT run with `--dependency=afterok:<sft job id>`.

Every run evaluates its best checkpoint on all test sets at the end and writes `$OPTIO_RUNS/<backbone>/<name>/test_results.json`.

## 4. Results, table by table

`RUN` below is a run folder, e.g. `$OPTIO_RUNS/qwen2-audio/optio_original_rlcd`.
Results use the RLCD runs unless the table says SFT.

| paper result | runs | command |
| --- | --- | --- |
| In-domain results, Qwen2-Audio and Qwen3-Omni (Tables 2–3), and every metric per decision type (appendix) | `*_original_sft`, `*_original_rlcd` | read `RUN/test_results.json` (accuracy, ECE, EER, Pearson, ... per test set; MMAU / MMSU / MMAR are in the same file) |
| Zero-shot reference of the held-out benchmarks | base models | `python scripts/zeroshot.py --backbone qwen2-audio --manifest $OPTIO_DATA/mmau/test.jsonl --out zs_mmau.jsonl` (also `mmsu`, `mmar`, and `--backbone qwen3-omni`) |
| Accuracy as more options are presented (Figure 2) | `*_original_rlcd` | `optio-stress RUN option-counts` |
| ESC-50 with up to 219 options | `*_original_rlcd` | `optio-stress RUN many-options` |
| Rating scales of other lengths | `*_original_rlcd`, `optio_improved_rlcd` | `optio-stress RUN score-levels` |
| Generation through the LM head: LibriSpeech WER, Clotho CIDEr | all RLCD runs and the base models | `scripts/generation_eval.py`, see below |
| Held-out benchmarks through the LM head | all RLCD runs | `python scripts/zeroshot.py --model RUN --manifest $OPTIO_DATA/mmau/test.jsonl --out lm_mmau.jsonl` (also `mmsu`, `mmar`) |
| Original vs improved recipe (Tables on the improved recipe) | `*_improved_rlcd` vs `*_original_rlcd` | `test_results.json` of each |
| Question following and robustness to wording | all RLCD runs | `optio-stress RUN probe robustness` |
| Anchor strength (appendix) | SFT, original recipe | `optio-train --config configs/paper/qwen2-audio/optio_original_sft.yaml --set backbone_anchor=100 out=$OPTIO_RUNS/anchor/opt_100` (and 1000, 0) |
| Rank of the Optio maps (appendix) | SFT, original recipe | `--set opt_rank=64 out=...` on `optio_original_sft.yaml` (Qwen2-Audio: 0, 64, 128, 512; Qwen3-Omni: 0, 64, 512) |
| Three seeds of the final models (appendix) | `optio_improved_*` | see [Seeds](#seeds-and-run-to-run-variation) |

**The stress tests.**
`optio-stress RUN TEST...` loads the model once and runs the tests named (or `all`).
Results go to `RUN/stress/<test>/` and a summary to `RUN/stress/summary.json`; existing prediction files are kept, so an interrupted run resumes:

| test | what it asks |
| --- | --- |
| `option-counts` | every choice test set re-asked with its own labels only (the control), then with 4, 13, 20, 30 and 40 options (the gold answer plus labels of the same and other datasets), about 1,000 questions per set |
| `many-options` | ESC-50 with all 50 labels plus up to 169 AudioSet class names that describe no ESC-50 sound: 50 to 219 options, 1,000 clips |
| `robustness` | the same questions with paraphrased options or questions, or with a duplicated option |
| `probe` | MELD emotion questions with three extra options true of every clip (speaker gender, "a human voice"), and Common Voice gender questions with the seven emotions as extra options |
| `score-levels` | NISQA overall and VoiceMOS re-asked with 3, 5, 7 and 10 levels |

The Jev head runs only up to 64 options.

**Generation.**
Build the two manifests once, then generate and score for each model and for the base models:

```bash
python scripts/generation_eval.py manifests --librispeech DIR --clotho DIR --out $OPTIO_DATA/gen
python scripts/generation_eval.py run RUN --manifest $OPTIO_DATA/gen/librispeech_test_clean.jsonl --out RUN/gen_librispeech.jsonl
python scripts/generation_eval.py run RUN --manifest $OPTIO_DATA/gen/clotho_eval.jsonl --out RUN/gen_clotho.jsonl
python scripts/generation_eval.py run --base qwen2-audio --manifest ... --out base_librispeech.jsonl
python scripts/generation_eval.py score RUN/gen_librispeech.jsonl RUN/gen_clotho.jsonl
```

`DIR` holds LibriSpeech (`LibriSpeech/test-clean`) and the Clotho v2.1 evaluation split (`clotho_captions_evaluation.csv` and `evaluation/`); see [Datasets](datasets.md#evaluation-only-sets).
Decoding is greedy, with one fixed prompt per task.

## Expected results of the released models

The released models are the `optio_improved_rlcd` runs.
On the test sets:

| set (metric) | Optio-Qwen2-Audio-7B | Optio-Qwen3-Omni-30B-A3B |
| --- | --- | --- |
| CochlScene / NSynth / NonSpeech7k / MELD / CV gender (acc %) | 79.8 / 76.4 / 95.6 / 59.1 / 98.7 | 72.4 / 70.3 / 92.7 / 58.2 / 99.3 |
| Clotho-AQA / VoxCeleb1-O / PodSarc / In-the-Wild (EER %) | 19.35 / 12.17 / 23.43 / 10.43 | 17.49 / 8.51 / 21.99 / 2.62 |
| NISQA overall / VoiceMOS (Pearson) | 0.796 / 0.862 | 0.866 / 0.835 |
| MMAU / MMSU / MMAR (acc %, never trained on) | 67.8 / 57.8 / 48.6 | 74.3 / 72.6 / 66.4 |
| ESC-50 with 219 options (acc %) | 80.9 | 73.4 |

To check a released model without training, evaluate it directly:

```bash
optio-eval idiap/Optio-Qwen2-Audio-7B --manifest $OPTIO_DATA/cochlscene/test.jsonl --out cochlscene.jsonl
optio-stress idiap/Optio-Qwen2-Audio-7B many-options --out stress_q2
```

## Seeds and run-to-run variation

The main tables show one seed.
The appendix repeats the final models with seeds 1 and 2:

```bash
optio-train --config configs/paper/qwen2-audio/optio_improved_sft.yaml \
  --set seed=1 out=$OPTIO_RUNS/qwen2-audio/optio_improved_sft_seed1
optio-train --config configs/paper/qwen2-audio/optio_improved_rlcd.yaml \
  --set seed=1 out=$OPTIO_RUNS/qwen2-audio/optio_improved_rlcd_seed1 \
        init_weights=$OPTIO_RUNS/qwen2-audio/optio_improved_sft_seed1/best_weights.pt
```

The seed sets the data order, the augmentations and the LoRA initialization.
Expect differences of about 1–2 points between seeds on the held-out benchmarks, and less on the in-domain test sets.
Results also vary slightly with the GPU type and library versions; `requirements.txt` pins the versions we used.
