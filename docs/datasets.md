<!--
SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
SPDX-License-Identifier: Apache-2.0
-->

# Datasets

The released models were trained on eleven public datasets, asked as 15 tasks, and evaluated on four more.
This guide explains how to get each one and turn it into the manifests that training and evaluation read.
You only need it to [train from a base model](training.md) or to [reproduce the paper](reproducing.md); to fine-tune on your own data, see [Fine-tuning](finetuning.md).

- [Overview](#overview)
- [Download and prepare](#download-and-prepare)
- [Datasets that need a request or terms](#datasets-that-need-a-request-or-terms)
- [What you get](#what-you-get)
- [The training datasets](#the-training-datasets)
- [Evaluation-only sets](#evaluation-only-sets)
- [Licences](#licences)

## Overview

We do not redistribute any audio.
Two tools do the work:

- [`scripts/download_data.sh`](../scripts/download_data.sh) downloads every dataset that can be downloaded automatically, checks the files against their published checksums, and skips what is already done, so you can simply rerun it after a failure.
- `optio-prepare <dataset>` converts the audio to 16 kHz mono FLAC and writes the train, validation and test manifests with the questions, options and splits of the paper.

Everything goes under one folder, `$OPTIO_DATA`, which the paper configurations also read.

## Download and prepare

```bash
pip install -e ".[data]"
export OPTIO_DATA=/path/to/data

bash scripts/download_data.sh cochlscene nsynth nonspeech7k   # or: all
optio-prepare cochlscene
optio-prepare nsynth
optio-prepare nonspeech7k
```

Each download lands in `$OPTIO_DATA/<dataset>/raw`, which is where `optio-prepare` looks by default.
If you already have a copy somewhere else, point to it with `--raw`:

```bash
optio-prepare nsynth --raw /datasets/nsynth
```

`optio-prepare` options:

| option | what it does |
| --- | --- |
| `--root DIR` | data root (default `$OPTIO_DATA`) |
| `--raw DIR` | the downloaded dataset (default `<root>/<dataset>/raw`) |
| `--dev-wav DIR` | VoxCeleb1 only: your copy of the dev audio |
| `--ffmpeg PATH` | MELD and Common Voice: the ffmpeg to use for decoding |
| `--workers N` | parallel audio conversion (default 8) |

The script needs `wget`, `unzip` and `7z` (CochlScene); BVCC also needs `sox` and a C compiler, and PodSarc needs `gdown`, which `pip install -e ".[data]"` installs.

## Datasets that need a request or terms

Four datasets cannot be fetched without you agreeing to something first:

**VoxCeleb1** (speaker verification).
Request access on the [VoxCeleb page](https://mm.kaist.ac.kr/datasets/voxceleb/); the organisers send you a key by email.
The script uses it to download the test audio:

```bash
VOX_KEY=<your key> bash scripts/download_data.sh voxceleb1
optio-prepare voxceleb1 --dev-wav /path/to/voxceleb1/dev/wav    # folders id*/<video>/*.wav
```

Training pairs come from the dev audio, which you download through the same access (the script cannot fetch it).
The test set is the cleaned VoxCeleb1-O trial list.

**MELD** (emotion).
Download `MELD.Raw` from the [MELD page](https://affective-meld.github.io/), extract the three video archives, and run:

```bash
optio-prepare meld --raw /path/to/MELD.Raw
```

It needs the `*_sent_emo.csv` files and the video folders (`train_splits`, `dev_splits_complete`, `output_repeated_splits_test`); the audio is extracted from the videos with ffmpeg.

**Common Voice 11, Mandarin (zh-CN)** (speaker gender).
Accept the terms of [mozilla-foundation/common_voice_11_0](https://huggingface.co/datasets/mozilla-foundation/common_voice_11_0) on Hugging Face, download the `zh-CN` transcripts and audio, and extract the audio archives so that the folder holds `transcript/zh-CN/*.tsv` and `audio/zh-CN/<split>/<shard>/`.
Then:

```bash
optio-prepare cvgender --raw /path/to/common_voice_11_0
```

**BVCC** (VoiceMOS 2022, speech naturalness).
The script downloads the main track and runs its official scripts, which download the Blizzard Challenge audio and ask you to accept the Blizzard terms of use (research only):

```bash
bash scripts/download_data.sh bvcc
optio-prepare bvcc
```

## What you get

For each dataset, `optio-prepare` writes:

```
$OPTIO_DATA/cochlscene/
├── raw/                 # the download
├── audio16k/            # 16 kHz mono FLAC
├── train.jsonl
├── val.jsonl
└── test.jsonl
```

NISQA has one folder per rating (`nisqa/overall/`, `nisqa/noise/`, ...), and evaluation-only sets have only `test.jsonl`.
Once a dataset is prepared, its `raw/` folder is no longer needed, except for VoxCeleb1, whose manifests point to the original audio (keep `raw/` and your dev folder).

Each line of a manifest is one question:

```json
{"id": "Cafe_user0438_15293261_006", "dataset": "cochlscene", "split": "test", "primitive": "choice",
 "audio": ["$OPTIO_DATA/cochlscene/audio16k/test/Cafe/Cafe_user0438_15293261_006.flac"],
 "question": "In which acoustic scene was this audio recorded?",
 "candidates": ["inside a bus", "a cafe", "inside a car", "a crowded indoor space", "inside an elevator",
                "a kitchen", "a park", "a residential area", "a restaurant", "a restroom", "a street",
                "inside a subway train", "a subway station"],
 "target": 1}
```

This is the same format you use for your own data; [Fine-tuning](finetuning.md#1-write-your-data-as-manifests) describes every field.

## The training datasets

| dataset | task | type | train / val / test | splits |
| --- | --- | --- | --- | --- |
| [CochlScene](https://zenodo.org/records/7080122) | acoustic scene (13) | choice | 55,439 / 12,989 / 7,687 | official train / test; val = 10 % of the train recording users |
| [NSynth](https://magenta.tensorflow.org/datasets/nsynth) | instrument family (11) | choice | 289,205 / 12,678 / 4,096 | official |
| [NonSpeech7k](https://zenodo.org/records/6967442) | non-speech human sound (7) | choice | 5,710 / 579 / 725 | official train / test; val = 10 % of the train source recordings |
| [MELD](https://affective-meld.github.io/) | emotion (7) | choice | 9,988 / 1,108 / 2,610 | official |
| [Common Voice 11 zh-CN](https://huggingface.co/datasets/mozilla-foundation/common_voice_11_0) | speaker gender (2) | choice | 10,795 / 1,042 / 546 | official dev / test (class-balanced); train from speakers absent from both |
| [Clotho-AQA](https://zenodo.org/records/6473207) | yes / no question about a sound | yes / no | 4,691 / 1,376 / 1,892 | official; the target is the share of the 3 annotators who said yes |
| [VoxCeleb1](https://mm.kaist.ac.kr/datasets/voxceleb/) | same speaker in two clips? | yes / no | 80,000 / 2,000 / 37,611 pairs | train and val pairs from disjoint dev speakers; train = 40,000 random pairs + 40,000 pairs in which 80 % of the different-speaker pairs have the same gender (`train.jsonl`, `train_hardneg.jsonl`); test = VoxCeleb1-O (cleaned) |
| PodSarc (Interspeech 2025) | sarcasm | yes / no | 8,742 / 1,053 / 1,229 | ours: episode-disjoint 80 / 10 / 10 |
| [In-the-Wild](https://huggingface.co/datasets/mueller91/In-The-Wild) | genuine speech or deepfake | yes / no | 22,990 / 1,967 / 6,822 | ours: speaker-disjoint |
| [NISQA Corpus](https://zenodo.org/records/4728081) | speech quality: overall, noise, coloration, discontinuity, loudness (5 tasks) | score (1–5) | 11,020 / 2,700 / 712 per task | official (the test set joins the three NISQA test sets) |
| [BVCC](https://zenodo.org/records/6572573) (VoiceMOS 2022) | naturalness of synthetic speech (MOS) | score (1–5) | 4,945 / 1,061 / 1,062 | official |

The question and option texts of each task are in [`optio/data/prepare.py`](../optio/data/prepare.py).

**Our own splits.**
PodSarc and In-the-Wild have no official split, so we made one that keeps episodes (PodSarc) or speakers (In-the-Wild) on one side only.
`optio-prepare` uses a fixed seed, so you get the same split as the paper.

**Speaker gender.**
Qwen-Audio-Jev used DiDiSpeech for this task, which was not available to us; we used Mandarin Common Voice instead.

## Evaluation-only sets

These are never used for training or for choosing checkpoints.

| set | what it tests | size | get it |
| --- | --- | --- | --- |
| [ESC-50](https://github.com/karolpiczak/ESC-50) | many options: all 50 sound classes, plus up to 169 extra AudioSet names in the stress test | 2,000 clips | `download_data.sh esc50`, `optio-prepare esc50` |
| [MMAU](https://huggingface.co/datasets/gamma-lab-umd/MMAU-test-mini) test-mini | held-out audio understanding benchmark | 1,000 questions | `download_data.sh mmau`, `optio-prepare mmau` |
| [MMSU](https://huggingface.co/datasets/ddwang2000/MMSU) | held-out speech understanding benchmark | 5,000 questions | `download_data.sh mmsu`, `optio-prepare mmsu` |
| [MMAR](https://github.com/ddlBoJack/MMAR) | held-out audio reasoning benchmark | 1,000 questions | `download_data.sh mmar`, `optio-prepare mmar` |
| [LibriSpeech](https://www.openslr.org/12) test-clean | text generation: transcription (WER) | 2,620 utterances | download from OpenSLR |
| [Clotho v2.1](https://zenodo.org/records/4783391) evaluation | text generation: captioning (CIDEr) | 1,045 clips | download from Zenodo |

For the generation check, put LibriSpeech (`LibriSpeech/test-clean`) and the Clotho evaluation split (`clotho_captions_evaluation.csv` and `evaluation/`) in folders of your choice and build the manifests with `scripts/generation_eval.py manifests` (see [Reproducing the paper](reproducing.md)).

## Licences

Read each dataset's licence before you use it.
Several are non-commercial or research-only, and this applies to anything you train on them.

| dataset | licence / terms |
| --- | --- |
| CochlScene | CC BY-SA 3.0 |
| NSynth | CC BY 4.0 |
| NonSpeech7k | non-commercial |
| MELD | GPL-3.0 annotations; the audio comes from the TV series *Friends* (copyrighted) |
| Common Voice 11 | CC0 |
| Clotho-AQA | MIT (questions and answers); per-clip Creative Commons licences from Freesound |
| VoxCeleb1 | CC BY 4.0 (the rights to the source videos stay with their owners) |
| PodSarc | CC BY-NC 4.0 |
| In-the-Wild | see the dataset page |
| NISQA Corpus | per source, partly research-only |
| BVCC | BSD-3 (ratings); Blizzard Challenge audio, research only |
| ESC-50 | CC BY-NC 3.0 |
| MMAU / MMSU / MMAR | CC BY-NC 4.0 / MIT / CC BY-NC 4.0 |
| LibriSpeech / Clotho | CC BY 4.0 / per-clip Creative Commons |

The small lists in [`data/`](../data) are ours (Apache-2.0), except `esc50_audioset_distractors.txt`, which holds class names from the [AudioSet ontology](https://research.google.com/audioset/ontology/) (CC BY 4.0).
