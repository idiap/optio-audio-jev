---
license: apache-2.0
base_model: Qwen/Qwen3-Omni-30B-A3B-Instruct
library_name: optio
pipeline_tag: audio-classification
language:
- en
tags:
- audio
- speech
- audio-classification
- calibration
- decision
- jev
- optio
- decision-model
---

![Optio-Audio-Jev](optio-banner.png)

# Optio-Qwen3-Omni-30B-A3B

**Optio-Qwen3-Omni-30B-A3B is an open audio decision model** (a System One / Jev-style model).
Ask a *decision* question about audio, such as *which of these options?*, *yes or no?* or *how good, from 1 to 5?*, and it returns a calibrated probability for every answer from one forward pass, without generating text.
It is:

- **Built for audio and any number of options.**
  Unlike decision models with a fixed set of outputs, Optio scores the options you write, in your own words and as many as you need.
- **A decision and language model in one.**
  It is designed and trained to support two modalities, decisions and text generation, and can switch dynamically to generating text (transcriptions, captions, open answers) like its base model.
  One model, both modalities, no second model to deploy.
- **Easy to use and deploy.**
  Supports Hugging Face's new [decision pipeline](https://huggingface.co/blog/decision), and serves over HTTP with TypeSafe's [System One API](https://docs.typesafe.ai/api/system-one).
- **Fully open.**
  The code, the training recipes and the weights, all under Apache-2.0.

## How it works

![How Optio works: the hidden state of the decision is compared with the hidden state of each option's [OPT] token; the closer they are, the higher the option's probability.](optio-how-it-works.png)

Each option is followed by an `[OPT]` token.
In a single forward pass, Optio encodes each option as the hidden state of its `[OPT]` token, and its decision as one hidden state.
Optio learns to encode them so that the decision's hidden state is closest to the hidden state of the correct option; the closer the decision is to an option, the higher that option's probability, without writing any text.

This design brings three things:

- **Any options, and any number of them.**
  Unlike decision models with a fixed set of outputs, Optio scores each option from the option itself (the hidden state of its `[OPT]` token), not from a fixed output slot, so the options can be any text and as many as you need, including options it never saw in training.
- **One mechanism for every decision type.**
  Unlike methods that learn a separate readout for each type, the same method answers all three [decision types](https://github.com/idiap/optio-audio-jev/blob/main/docs/usage.md#asking-questions), `choice`, `noul` (yes / no) and `score` (ratings): a yes / no question compares the decision with *yes* and *no*, and a rating compares it with each level.
- **Text generation is kept.**
  Optio only reads hidden states and leaves the language-model head untouched, so the same model still generates text like its base model when needed, with no second model to deploy.

## Usage

**To run it:** ~65 GB in bf16: one 80 GB GPU, or two smaller GPUs with `OPTIO_DEVICE_MAP=balanced`.

```bash
pip install git+https://github.com/idiap/optio-audio-jev
```

Both ways below run the same model and give the same answers.
Both need the `optio` package (installed above): Hugging Face transformers has no built-in model class for Optio yet, and its decision pipeline does not take audio yet, so each model repository declares its own `decision` pipeline (`optio_decision.py`, which imports this package; the code is in `optio/hf.py`).
That is why the transformers call needs `trust_remote_code=True`.
Loading a model downloads it (and, for the LoRA one, its base model) the first time.

### With transformers

The [decision pipeline](https://huggingface.co/blog/decision) of transformers, with the same requests and answers (answers keyed by question name):

```python
from transformers import pipeline

decide = pipeline("decision", model="idiap/Optio-Qwen3-Omni-30B-A3B", trust_remote_code=True)

questions = {
    "scene":   {"type": "choice", "instructions": "Where was this recorded?",
                "criteria": {"cafe": "in a cafe", "park": "in a park", "street": "on a street",
                             "bus": "inside a bus"}},
    "speech":  {"type": "noul", "instructions": "Does the recording contain speech?"},
    "quality": {"type": "score", "instructions": "How good is the audio quality?",
                "criteria": ["bad", "poor", "fair", "good", "excellent"]},
}
answers = decide({"state": "clip.wav", "questions": questions})

print(answers["scene"]["choice"], answers["scene"]["probabilities"])     # the option and P(option)
print(answers["speech"]["noul"])                                         # P(yes)
print(answers["quality"]["score"], answers["quality"]["probabilities"])  # expected level (0-4) and P(level)
```

The audio can also be given as an array, as several clips, or as base64 assets referenced from the state, as in the HTTP API (`POST /v1/systemone`):

```python
import base64

import soundfile as sf

speech = {"speech": {"type": "noul", "instructions": "Does the recording contain speech?"}}

# an array, at its own sampling rate (resampled to 16 kHz)
audio, sr = sf.read("clip.wav", dtype="float32")
print(decide({"state": {"array": audio, "sampling_rate": sr}, "questions": speech}))

# two clips in one question
same = {"same": {"type": "noul", "instructions": "Are the two recordings from the same speaker?"}}
print(decide({"state": ["enrol.wav", "test.wav"], "questions": same}))

# a System One asset: base64 audio, referenced from the state by its key
clip = {"type": "audio", "format": "wav",
        "data_base64": base64.b64encode(open("clip.wav", "rb").read()).decode()}
print(decide({"state": "<clip>", "questions": speech, "assets": {"<clip>": clip}}))
```

### With the optio library

The same model without the pipeline.
`predict` takes the audio (a path, an array at 16 kHz, `{"array": ..., "sampling_rate": ...}`, or a list of them) and the same questions, and also returns the token usage, and the warnings and notes on the request:

```python
from optio import OptioModel

model = OptioModel.from_pretrained("idiap/Optio-Qwen3-Omni-30B-A3B")

questions = {
    "scene":   {"type": "choice", "instructions": "Where was this recorded?",
                "criteria": {"cafe": "in a cafe", "park": "in a park", "street": "on a street",
                             "bus": "inside a bus"}},
    "speech":  {"type": "noul", "instructions": "Does the recording contain speech?"},
    "quality": {"type": "score", "instructions": "How good is the audio quality?",
                "criteria": ["bad", "poor", "fair", "good", "excellent"]},
}
res = model.predict("clip.wav", questions)

answers = res["answers"]                # the same answers as the pipeline's
print(answers["scene"]["choice"], answers["scene"]["probabilities"])
print(res["usage"], res["warnings"], res["info"])
```

To run it as a server with TypeSafe's System One API (`POST /v1/systemone`, the same endpoint that `transformers serve` and llama.cpp expose for decision models): `optio-serve idiap/Optio-Qwen3-Omni-30B-A3B --port 8000` (add `--demo` for a browser demo page); it runs on vLLM, the faster backend, when installed with `pip install "optio-audio-jev[vllm] @ git+https://github.com/idiap/optio-audio-jev"` (see [Serving over HTTP](https://github.com/idiap/optio-audio-jev/blob/main/docs/serving.md)).
To fine-tune it on your own data, set `init_from: idiap/Optio-Qwen3-Omni-30B-A3B` in a training config, and calibrate its probabilities on your validation data with `optio-calibrate` (see [Fine-tuning](https://github.com/idiap/optio-audio-jev/blob/main/docs/finetuning.md)).

## Results

Results on the test sets of the training datasets (the paper's splits) and on held-out benchmarks never used for training:

| set | metric | Optio-Qwen3-Omni-30B-A3B |
| --- | --- | --- |
| CochlScene · NSynth · NonSpeech7k · MELD · CV gender | accuracy % | 72.4 · 70.3 · 92.7 · 58.2 · 99.3 |
| Clotho-AQA · VoxCeleb1-O · PodSarc · In-the-Wild | EER % | 17.49 · 8.51 · 21.99 · 2.62 |
| NISQA overall · noise · coloration · discontinuity · loudness | Pearson | 0.866 · 0.796 · 0.789 · 0.838 · 0.770 |
| VoiceMOS 2022 | Pearson | 0.835 |
| MMAU test-mini · MMSU · MMAR | accuracy % | 74.3 · 72.6 · 66.4 |
| ESC-50 with 50 · 64 · 100 · 150 · 200 · 219 options | accuracy % | 85.0 · 84.3 · 81.8 · 78.6 · 73.3 · 73.4 |

The model can still generate free text through the backbone's own LM head: LibriSpeech test-clean WER 1.58 % (base model 1.57 %); Clotho captioning CIDEr 8.0 (base 7.7).

## Training

This model is [Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) trained with Optio.
It is part of the **Optio-Audio-Jev** family (Idiap Research Institute), described in the paper [*Optio-Audio-Jev: An Open, Truly Unified Interface for Audio Decisions*](https://arxiv.org/abs/2612.04027).
The code, the training recipes, the paper's experiments and the [guides](https://github.com/idiap/optio-audio-jev#-documentation) are at <https://github.com/idiap/optio-audio-jev>.

- **Weights:** LoRA adapters (rank 16, alpha 32) on the attention of the thinker's decoder (query, key, value, output) and audio encoder (query, key, value), the trained audio adaptor, and the Optio readout; the base model is downloaded from its own repository.
- **Files:** `adapter.safetensors` (LoRA and adaptor weights), `readout.safetensors` (the Optio readout) and `readout_config.json`.
- **Training:** improved recipe (off-question distractors and option paraphrases), SFT then RLCD (calibration); config `configs/paper/qwen3-omni/optio_improved_rlcd.yaml`.
  The readout compares the two states through small learned maps (r = 64).

The model was trained on eleven datasets (15 tasks) covering the three decision types (choice, yes / no and score): CochlScene, NSynth, NonSpeech7k, MELD, Common Voice 11 zh-CN (speaker gender), Clotho-AQA, VoxCeleb1, PodSarc, In-the-Wild, NISQA Corpus and BVCC (VoiceMOS 2022).
This repository contains no audio.
Used for evaluation only: ESC-50, MMAU, MMSU, MMAR, LibriSpeech test-clean and Clotho v2.1.

## License

The model weights are released under **[Apache-2.0](LICENSE)**, the same licence as the base model [Qwen/Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct).
The code in the repository is also Apache-2.0.
The datasets used for training and their licences are listed in [Datasets](https://github.com/idiap/optio-audio-jev/blob/main/docs/datasets.md#licences).

## Intended use and limitations

- Intended for decisions about audio: classification with options written at query time, yes/no questions and ratings.
- Each answer has probabilities, calibrated with RLCD, and a `confidence` in the answer given (0 = chance, 1 = certain; not a probability), defined for choice and score as in Hugging Face's decision models.
  For yes / no, `noul` is P(yes) and the confidence is |P(yes) − P(no)|, whether the answer is yes or no.
  See [Reading the answers](https://github.com/idiap/optio-audio-jev/blob/main/docs/usage.md#reading-the-answers) for when to use which.
- The probabilities are calibrated on the training distribution.
  Before relying on them in a new domain, recalibrate them with `optio-calibrate` (temperature scaling) on a few hundred labelled examples (see [Fine-tuning](https://github.com/idiap/optio-audio-jev/blob/main/docs/finetuning.md#6-calibrating-the-probabilities)).
- Accuracy drops as the number of options grows into the hundreds (see the table above) and on questions far from the training tasks.
  On the held-out benchmarks the model gains on some and loses on others against the base model.
- Not for identifying people.
  The VoxCeleb1 task is pairwise same-speaker verification only.
  Speaker-gender and emotion predictions can be wrong and must not be used to make decisions about individuals.
- Questions are in English.
  The audio includes English and Mandarin speech (Common Voice zh-CN).

## Citation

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

## Contact

Sergio Burdisso (sergio.burdisso@idiap.ch)

For bugs and feature requests, please open an issue on [GitHub](https://github.com/idiap/optio-audio-jev/issues).
