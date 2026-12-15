<!--
SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
SPDX-License-Identifier: Apache-2.0
-->

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/optio-logo-dark.svg">
  <img src="assets/optio-logo.svg" alt="Optio-Audio-Jev" width="475">
</picture>

### An Open, Truly Unified Interface for Audio Decisions

[![Paper](https://img.shields.io/badge/arXiv-2612.04027-b31b1b.svg)](https://arxiv.org/abs/2612.04027)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-Optio--Audio--Jev-ffcc00.svg)](https://huggingface.co/collections/Idiap/optio-audio-jev) [![System One API](https://img.shields.io/badge/API-System%20One-6f42c1.svg)](https://docs.typesafe.ai/api/system-one) [![transformers decision pipeline](https://img.shields.io/badge/%F0%9F%A4%97%20transformers-decision%20pipeline-ffcc00.svg)](https://huggingface.co/blog/decision) [![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab.svg?logo=python&logoColor=white)](pyproject.toml) [![Code and weights: Apache-2.0](https://img.shields.io/badge/code%20%26%20weights-Apache--2.0-2ea44f.svg)](LICENSE) [![CI](https://github.com/idiap/optio-audio-jev/actions/workflows/ci.yml/badge.svg)](https://github.com/idiap/optio-audio-jev/actions/workflows/ci.yml)

**2 open models** · **3 decision types** · **any number of options** · **one forward pass** · **decisions and text in one model**

[![Try the live demo on Hugging Face Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-lg.svg)](https://huggingface.co/spaces/sergioburdisso/optio-audio-jev-demo)

[Quick start](#-quick-start) · [Demo](docs/demo.md) · [Usage](docs/usage.md) · [Serving](docs/serving.md) · [Fine-tuning](docs/finetuning.md) · [Training](docs/training.md) · [Datasets](docs/datasets.md) · [Reproducing the paper](docs/reproducing.md) · [Models](#-models) · [Paper](https://arxiv.org/abs/2612.04027) · [Citation](#-citation)

</div>

---

**Optio-Audio-Jev is an open audio decision model** (a System One / Jev-style model).
Ask a *decision* question about audio, such as *which of these options?*, *yes or no?* or *how good, from 1 to 5?*, and it returns a calibrated probability for every answer from one forward pass, without generating text.
Optio models are:

- **Built for audio and any number of options.**
  Unlike decision models with a fixed set of outputs, Optio scores the options you write, in your own words and as many as you need.
- **Decision and language models in one.**
  They are designed and trained to support two modalities, decisions and text generation, and can switch dynamically to generating text (transcriptions, captions, open answers) like their base model.
  One model, both modalities, no second model to deploy.
- **Easy to use and deploy.**
  Supports Hugging Face's new [decision pipeline](https://huggingface.co/blog/decision), and serves models over HTTP with TypeSafe's [System One API](https://docs.typesafe.ai/api/system-one).
- **Fully open.**
  The code, the training recipes and the two released models, all under Apache-2.0.

https://github.com/user-attachments/assets/9446945f-58dc-44f7-8ff4-4310cec00b22

## 💡 How it works

<p align="center">
  <img src="assets/optio-how-it-works.png" alt="The audio, the question and the options go through the audio LLM in one forward pass; the hidden state of the decision is compared with the hidden state of each option's [OPT] token, and the closer they are, the higher the option's probability: a cafe 0.03, a park 0.02, on a street 0.95." width="860">
</p>

Each option is followed by an `[OPT]` token.
In a single forward pass, Optio encodes each option as the hidden state of its `[OPT]` token, and its decision as one hidden state.
Optio learns to encode them so that the decision's hidden state is closest to the hidden state of the correct option; the closer the decision is to an option, the higher that option's probability, without writing any text.

This design brings three things:

- **Any options, and any number of them.**
  Unlike decision models with a fixed set of outputs, Optio scores each option from the option itself (the hidden state of its `[OPT]` token), not from a fixed output slot, so the options can be any text and as many as you need, including options it never saw in training.
- **One mechanism for every decision type.**
  Unlike methods that learn a separate readout for each type, the same method answers all three [decision types](docs/usage.md#asking-questions), `choice`, `noul` (yes / no) and `score` (ratings): a yes / no question compares the decision with *yes* and *no*, and a rating compares it with each level.
- **Text generation is kept.**
  Optio only reads hidden states and leaves the language-model head untouched, so the same model still generates text like its base model when needed, with no second model to deploy.

This repository contains the code of the paper [*Optio-Audio-Jev: An Open, Truly Unified Interface for Audio Decisions*](https://arxiv.org/abs/2612.04027) (Idiap Research Institute, 2026): the models, a Python library and HTTP server to use them, and everything needed to fine-tune them, train new ones and reproduce the paper.

## 🚀 Quick start

```bash
pip install git+https://github.com/idiap/optio-audio-jev
```

```python
from transformers import pipeline

decide = pipeline("decision", model="idiap/Optio-Qwen2-Audio-7B", trust_remote_code=True)

answers = decide({"state": "clip.wav", "questions": {
    "scene":   {"type": "choice", "instructions": "Where was this recorded?",
                "criteria": {"park": "outdoors, in a park", "street": "on a street", "bus": "inside a bus",
                             "cafe": "in a cafe or restaurant", "home": "at home"}},
    "speech":  {"type": "noul", "instructions": "Does the recording contain speech?"},
    "quality": {"type": "score", "instructions": "How good is the audio quality?",
                "criteria": ["bad", "poor", "fair", "good", "excellent"]},
}})
```

For a street recording:

```python
{"scene":   {"type": "choice", "choice": "street", "confidence": 0.9958,
             "probabilities": {"park": 0.0018, "street": 0.9966, "bus": 0.0001, "cafe": 0.0, "home": 0.0015}},
 "speech":  {"type": "noul", "noul": 0.016, "confidence": 0.968},
 "quality": {"type": "score", "score": 1.4508, "value": 2.4508, "range": [1, 5], "confidence": 0.4187, ...}}
```

`noul` is a yes / no question (the answer is P(yes)), and `score` a rating on the levels you list.
The same model also writes text: `OptioModel.from_pretrained(...).generate("clip.wav", "Describe this audio.")`.
To serve it over HTTP instead:

```bash
pip install "optio-audio-jev[vllm] @ git+https://github.com/idiap/optio-audio-jev"   # optional: serves faster with vLLM
optio-serve idiap/Optio-Qwen2-Audio-7B --port 8000    # API at http://127.0.0.1:8000/v1/systemone
```

## ⚙️ Installation

Python 3.11+ and a CUDA GPU.
To use the models, `pip install git+https://github.com/idiap/optio-audio-jev` is enough.
To serve them, add vLLM, which `optio-serve` then uses by default ([Serving over HTTP](docs/serving.md#vllm-or-transformers)): `pip install "optio-audio-jev[vllm] @ git+https://github.com/idiap/optio-audio-jev"`.
To train or reproduce the paper, install from a clone with the exact versions we used (Python 3.11, CUDA 12.4):

```bash
git clone https://github.com/idiap/optio-audio-jev && cd optio-audio-jev
pip install -r requirements.txt
pip install -e ".[data,generation]"
```

## 🎛️ Try the demo

Try it online in the [live demo on Hugging Face Spaces](https://huggingface.co/spaces/sergioburdisso/optio-audio-jev-demo), or run it yourself: start a server with `--demo` and open `http://127.0.0.1:8000/` in your browser:

```bash
optio-serve idiap/Optio-Qwen2-Audio-7B --port 8000 --demo
```

Upload or record a clip, write your own questions (choices, yes / no or ratings), and see the probability of every answer.
Add `--generate` to also let the same model answer in its own words (the server then runs on transformers).
See [The demo page](docs/demo.md).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/demo/demo-decisions-dark.png">
    <img src="assets/demo/demo-decisions.png" alt="The demo page: a street recording, three questions, and the probability of every answer" width="760">
  </picture>
</p>

## 🤗 Models

| model | base model | download | GPU memory to run it (bf16) |
| --- | --- | --- | --- |
| [`idiap/Optio-Qwen2-Audio-7B`](https://huggingface.co/idiap/Optio-Qwen2-Audio-7B) | [Qwen2-Audio-7B-Instruct](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct) | 16 GB | ~18 GB (e.g. one RTX 3090 / 4090) |
| [`idiap/Optio-Qwen3-Omni-30B-A3B`](https://huggingface.co/idiap/Optio-Qwen3-Omni-30B-A3B) | [Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) | 84 MB of adapters + the base model (~70 GB) | ~65 GB (one 80 GB GPU, or two smaller ones) |

Both are in the [Optio-Audio-Jev collection](https://huggingface.co/collections/Idiap/optio-audio-jev), under Apache-2.0 like their Qwen base models.
They were trained on eleven public datasets (15 tasks): acoustic scenes, instruments, non-speech sounds, emotion, speaker gender, questions about sounds, speaker verification, sarcasm, deepfake detection and speech quality.
The model cards give the details and limitations.

## 📊 Results

On the test sets of the training tasks, and on three benchmarks the models never saw in training:

| set (metric) | Optio-Qwen2-Audio-7B | Optio-Qwen3-Omni-30B-A3B |
| --- | --- | --- |
| CochlScene / NSynth / NonSpeech7k / MELD / CV gender (accuracy %) | 79.8 / 76.4 / 95.6 / 59.1 / 98.7 | 72.4 / 70.3 / 92.7 / 58.2 / 99.3 |
| Clotho-AQA / VoxCeleb1-O / PodSarc / In-the-Wild (EER %, lower is better) | 19.35 / 12.17 / 23.43 / 10.43 | 17.49 / 8.51 / 21.99 / 2.62 |
| NISQA overall / VoiceMOS (Pearson) | 0.796 / 0.862 | 0.866 / 0.835 |
| MMAU / MMSU / MMAR (accuracy %, never trained on) | 67.8 / 57.8 / 48.6 | 74.3 / 72.6 / 66.4 |
| ESC-50 with 219 options (accuracy %) | 80.9 | 73.4 |

The models were trained with at most 17 options per question; ESC-50 asks them to choose among up to 219.
The paper compares Optio with a decision head with fixed outputs (our reimplementation of the Jev head of Qwen-Audio-Jev) on both base models; [Reproducing the paper](docs/reproducing.md) explains how to rerun everything.

## 📖 Documentation

| guide | for when you want to ... |
| --- | --- |
| [Using the models](docs/usage.md) | ask questions from Python: question types, audio input, reading probabilities and confidence, text generation, tips |
| [Serving over HTTP](docs/serving.md) | run a server: requests and responses, two-clip questions, errors, deployment |
| [The demo page](docs/demo.md) | try a model in your browser, with your own audio and questions |
| [Fine-tuning](docs/finetuning.md) | adapt a released model to your own data, calibrate it and share it |
| [Training](docs/training.md) | train Optio on a base audio LLM: SFT, RLCD, settings, compute |
| [Datasets](docs/datasets.md) | download and prepare the paper's datasets |
| [Reproducing the paper](docs/reproducing.md) | rerun the 16 training runs and every table |

## 📝 Citation

```bibtex
@misc{optio2026,
  title         = {Optio-Audio-Jev: An Open, Truly Unified Interface for Audio Decisions},
  author        = {Burdisso, Sergio and Watawana, Hasindri and Moreno-Galv{\'a}n, Diego A. and Kumar, Shashi and Labrak, Yanis and S{\'a}nchez-Cort{\'e}s, Dairazalia and Villatoro-Tello, Esa{\'u} and Motlicek, Petr},
  year          = {2026},
  eprint        = {2612.04027},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  url           = {https://arxiv.org/abs/2612.04027},
}
```

## 🗂️ What's in this repository

```
optio/            the package
  api.py            OptioModel: predict (decisions) and generate (text)
  server.py         the HTTP server (optio-serve), with an optional demo page
  vllm/             the models on vLLM (OptioVLLM), the default backend of optio-serve when vLLM is installed
  hf.py             the transformers pipeline("decision", ..., trust_remote_code=True)
  backbone.py       Qwen2-Audio-7B-Instruct and Qwen3-Omni-30B-A3B-Instruct (thinker) wrappers
  readouts.py       Optio and the Jev head (baseline)
  prompts.py        how a question and its options are written in the prompt
  dataset.py        manifests -> training / evaluation examples (option sampling, augmentation, stress protocols)
  train.py          SFT and RLCD training (optio-train)
  evaluate.py       predictions and metrics (optio-eval)
  calibrate.py      temperature calibration on validation data (optio-calibrate)
  stress.py         the paper's stress tests (optio-stress)
  model.py          loading and exporting models (Hub, export folders, training runs; optio-export)
  data/             manifest format and dataset preparation (optio-prepare, optio-check-manifest)
docs/             the guides above
configs/paper/    the 16 training configurations of the paper (2 base models x 2 readouts x 2 recipes x SFT / RLCD)
configs/finetune/ starting points for your own data
data/             label pools, paraphrase tables and probe lists used by training and the stress tests
scripts/          dataset download, zero-shot baseline, text-generation evaluation
recipes/slurm/    a self-requeueing Slurm job for long training runs
examples/         a toy dataset to try fine-tuning in minutes, and an HTTP client
model_cards/      the Hugging Face model cards of the released models
assets/           logo, figure and demo screenshots
tests/            unit tests (CPU, no model download)
```

The unit tests run on CPU, without downloading a model: `pip install -e ".[dev]"`, then `pytest tests`.

## ⚖️ License

The code is licensed under Apache-2.0 (`LICENSE`), Copyright © 2026 Idiap Research Institute.
The REUSE metadata in `REUSE.toml` covers every file, including the third-party AudioSet class names (CC BY 4.0).
The released model weights are also Apache-2.0, the licence of their Qwen base models (see the model cards).
The datasets keep their own licences: see [Datasets](docs/datasets.md#licences).
