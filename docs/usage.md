<!--
SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
SPDX-License-Identifier: Apache-2.0
-->

# Using the models in Python

This guide shows how to ask the released models questions from Python, what the answers contain, and how to get the best results.
To serve a model over HTTP instead, see [Serving over HTTP](serving.md).

- [Requirements](#requirements)
- [Your first decision](#your-first-decision)
- [Asking questions](#asking-questions)
- [Giving the audio](#giving-the-audio)
- [Reading the answers](#reading-the-answers)
- [Generating text with the same model](#generating-text-with-the-same-model)
- [Speed and memory](#speed-and-memory)
- [Tips for good questions](#tips-for-good-questions)
- [Limitations](#limitations)

## Requirements

| | Optio-Qwen2-Audio-7B | Optio-Qwen3-Omni-30B-A3B |
| --- | --- | --- |
| GPU memory to run the model (bf16) | ~18 GB (e.g. one RTX 3090 / 4090, A100, H100) | ~65 GB: one 80 GB GPU, or two smaller GPUs with `OPTIO_DEVICE_MAP=balanced` |
| Download | ~16 GB (the full fine-tuned model) | ~84 MB of adapters, plus the base model Qwen3-Omni-30B-A3B-Instruct (about 70 GB) on first use |
| Python / packages | Python 3.11+, PyTorch with CUDA, transformers ≥ 5.22 | same |

Install the `optio` package (it brings the right versions of transformers, peft and the other dependencies):

```bash
pip install git+https://github.com/idiap/optio-audio-jev
```

Both ways of using a model below need this package.
Hugging Face transformers has no built-in model class for Optio yet, and its decision pipeline does not take audio yet, so each model repository ships a small file (`optio_decision.py`) that loads the model through this package.
That is also why the transformers call needs `trust_remote_code=True`.

## Your first decision

Both ways run the same model and return the same answers.
Use whichever fits your code.

**With transformers**, through Hugging Face's [decision pipeline](https://huggingface.co/blog/decision):

```python
from transformers import pipeline

decide = pipeline("decision", model="idiap/Optio-Qwen2-Audio-7B", trust_remote_code=True)

questions = {
    "scene":   {"type": "choice", "instructions": "Where was this recorded?",
                "criteria": {"park": "outdoors, in a park", "street": "on a street", "bus": "inside a bus",
                             "cafe": "in a cafe or restaurant", "home": "at home"}},
    "speech":  {"type": "noul", "instructions": "Does the recording contain speech?"},
    "quality": {"type": "score", "instructions": "How good is the audio quality?",
                "criteria": ["bad", "poor", "fair", "good", "excellent"]},
}
answers = decide({"state": "clip.wav", "questions": questions})
```

**With the optio library**, without the pipeline.
`predict` returns the same answers, plus the token usage and notes about the request:

```python
from optio import OptioModel

model = OptioModel.from_pretrained("idiap/Optio-Qwen2-Audio-7B")
result = model.predict("clip.wav", questions)
answers = result["answers"]
print(result["usage"], result["warnings"], result["info"])
```

For a street recording, Optio-Qwen2-Audio-7B answers:

```python
{"scene":   {"type": "choice", "choice": "street", "confidence": 0.9958,
             "probabilities": {"park": 0.0018, "street": 0.9966, "bus": 0.0001, "cafe": 0.0, "home": 0.0015}},
 "speech":  {"type": "noul", "noul": 0.016, "confidence": 0.968},
 "quality": {"type": "score", "score": 1.4508, "value": 2.4508, "range": [1, 5], "confidence": 0.4187,
             "legend": {"0": "bad", "1": "poor", "2": "fair", "3": "good", "4": "excellent"},
             "probabilities": {"0": 0.1233, "1": 0.4054, "2": 0.3786, "3": 0.0825, "4": 0.0102}}}
```

All three questions were answered from the same clip in one batched forward pass, without generating any text.
The rest of this guide explains each part.

## Asking questions

Questions are a dictionary keyed by a name you choose; the answers come back under the same names.
Each question has a `type`, the question itself in `instructions`, and its possible answers in `criteria`.
This is the question format of TypeSafe's [System One API](https://docs.typesafe.ai/api/system-one).

| type | use it for | `criteria` | answer |
| --- | --- | --- | --- |
| `choice` | pick one of several options | a list of option texts, or a dictionary `{key: description}` (any number of options) | the chosen key and a probability per option |
| `noul` | yes / no | optional: `{"true": "what yes means"}` | P(yes) |
| `score` | a rating on an ordered scale | the levels, lowest first: a list, or an ordered dictionary `{level: description}`; 2 to 10 levels | the expected level and a probability per level |

**Choice.**
With a list, the option texts are also the answer keys.
With a dictionary, the model reads `"key: description"` and answers with the key, which is handy for short, stable keys:

```python
{"type": "choice", "instructions": "Which instrument is playing?",
 "criteria": ["a guitar", "a piano", "a violin", "drums", "a flute"]}

{"type": "choice", "instructions": "What is the speaker's emotion?",
 "criteria": {"neutral": "", "joy": "happy or excited", "anger": "angry or annoyed", "sadness": "sad"}}
```

An empty description leaves only the key (`"neutral"` above).
A question with a single option is answered without running the model.

**Yes / no** (`noul`).
Phrase the question so that *yes* is the case you care about.
`criteria.true` states what yes means, which helps when the question alone is ambiguous:

```python
{"type": "noul", "instructions": "Is the speaker being sarcastic?",
 "criteria": {"true": "the speaker means the opposite of what they say"}}
```

(`criteria.false` is accepted for compatibility, but the model was trained with a description of *yes* only, so it is not used; the response notes this in `info`.)

**Score.**
List the levels from lowest to highest.
The answer's `score` is the expected level index (0 to K−1).
Give `range` to also get the answer on your own scale in `value`, e.g. a MOS from 1 to 5:

```python
{"type": "score", "instructions": "How natural does this voice sound?",
 "criteria": ["very unnatural", "unnatural", "acceptable", "natural", "completely natural"], "range": [1, 5]}
```

Without `range`, level *i* is worth *i + 1* (a 1-to-K scale), and `info` says so.

## Giving the audio

`predict` and the pipeline's `state` take the audio in any of these forms:

| form | example |
| --- | --- |
| a file path (any format soundfile reads: wav, flac, ogg, mp3) | `"clip.wav"` |
| a 1-D float array at 16 kHz | `audio` |
| an array at another sampling rate (resampled to 16 kHz) | `{"array": audio, "sampling_rate": 44100}` |
| several clips for one question, e.g. two recordings to compare | `["enrol.wav", "test.wav"]` |
| base64 audio, as in the HTTP API (pipeline only) | `{"state": "<clip>", "assets": {"<clip>": {"type": "audio", "format": "wav", "data_base64": "..."}}}` |

Stereo is mixed down to mono.
Both models were trained on clips of up to 30 seconds.
Qwen2-Audio reads only the first 30 s of a clip; Qwen3-Omni reads longer clips.

Two clips in one question, e.g. speaker verification:

```python
same = {"same": {"type": "noul", "instructions": "Is the same person speaking in both recordings?"}}
model.predict(["enrol.wav", "test.wav"], same)
```

## Reading the answers

Every answer carries **probabilities** and a **confidence**.
They answer different questions.

**Probabilities** say how likely each answer is: one per option (choice) or level (score), and `noul` = P(yes) for yes / no (the answer is *yes* when P(yes) ≥ 0.5, and P(no) = 1 − P(yes)).
The released models are calibrated with RLCD, and slightly over-confident: on the test sets of the training tasks, answers given with probability 0.75–0.85 were right 74 % (Qwen2-Audio) and 76 % (Qwen3-Omni) of the time.
Use probabilities when you need the likelihood of an answer, to rank clips, or to combine answers.

**Confidence** says how sure the model is of the answer it gives, from 0 (no better than chance) to 1 (certain), whichever answer that is.
For choice and score it is defined as in Hugging Face transformers' decision models; transformers gives no confidence for yes / no, so Optio uses the 2-option form of the choice definition:

- choice: (p − 1/K) / (1 − 1/K), with p the probability of the chosen option and K the number of options.
  It is comparable across any number of options: p = 0.7 gives 0.4 with 2 options and 0.6 with 4.
- yes / no: |P(yes) − P(no)|.
  P(yes) = 0.7 (answer yes) and P(yes) = 0.3 (answer no) both give 0.4.
- score: how concentrated the probabilities are around the most likely level (0 for a flat distribution).

Confidence is not a probability (chance is 0).
Use it for thresholds, such as sending low-confidence answers to a person for review.

`predict` also returns:

- `usage`: `{"input_tokens": ..., "output_tokens": 0}` (no text is generated),
- `warnings`: anything that can make an answer wrong (with the Optio models: none in normal use),
- `info`: defaults that were applied, e.g. the score range.

Invalid questions (an unknown type, a score with 1 or 11 levels, ...) raise `optio.api.DecisionError` with a message saying what to fix.

## Generating text with the same model

Optio models still generate text with their original language-model head.
Use `generate` for transcriptions, captions or open answers about the same audio:

```python
model.generate("clip.wav", "Describe this audio in one sentence.", max_new_tokens=64)
# {"model": "Optio-Qwen2-Audio-7B", "text": "...", "usage": {"input_tokens": ..., "output_tokens": ...}}
```

Decoding is greedy.
On LibriSpeech test-clean the released Qwen2 model transcribes with 4.25 % WER (base model 6.27 %); see the model cards for more.

## Speed and memory

- All questions about the same audio are answered together, in batched forward passes of up to 16 questions (`model.chunk`).
  When a pass runs out of GPU memory, the chunk is halved automatically and kept.
- `model.prefix_cache = True` encodes the clip once and reuses it for every question: several times faster with many questions (on Qwen3-Omni, only for clips of a few minutes).
  Probabilities may change slightly.
- `OPTIO_DEVICE_MAP=balanced` (environment variable, set before loading) splits a model over all visible GPUs, e.g. Qwen3-Omni on two 48 GB GPUs.
- `OptioModel.from_pretrained(..., quantize="fp8")` stores the language model's weights in FP8: Qwen3-Omni then needs about 36 GB instead of 65 (one 40 or 48 GB GPU) and runs about as fast; Qwen2-Audio needs about 5 GB less but runs about 1.6 times slower.
  Accuracy stays the same (within ±1.2 points on each of our 15 test sets).
  It needs a GPU of compute capability 8.9 or more (L4, L40S, RTX 4090, H100), PyTorch 2.9 or later, and `pip install "optio-audio-jev[fp8] @ git+https://github.com/idiap/optio-audio-jev"`.
- Which questions share a forward pass can change the probabilities slightly, so a near-tie answer may flip.
- For many requests, run the model on vLLM (`pip install "optio-audio-jev[vllm] @ git+https://github.com/idiap/optio-audio-jev"`).
  `OptioVLLM` has the same `predict` and the same answers, and `predict_batch` answers many clips in one call; it cannot generate text:

  ```python
  from optio.vllm import OptioVLLM

  model = OptioVLLM.from_pretrained("idiap/Optio-Qwen2-Audio-7B")
  res = model.predict("clip.wav", questions)
  results = model.predict_batch([("a.wav", questions), ("b.wav", questions)])
  ```

## Tips for good questions

- **Write the options you actually want to choose between, in clear words.**
  The options are shuffled in training, so their order is not a cue, but their wording matters: in our tests, rewording the options changed 5 % (Qwen2-Audio) and 19 % (Qwen3-Omni) of the answers.
- **Make the options cover the possibilities.**
  The probabilities are shared among the options you give.
  If the true answer is not among them, the model still picks one of them.
  Add a catch-all such as "none of these" when that can happen.
- **Many options are fine.**
  The models were trained with up to 17 options (13 labels plus up to 4 off-question options) and still pick the right one among 219 options on ESC-50 73–81 % of the time.
- **Yes / no: ask for the positive case** ("Is someone laughing?"), and use `criteria.true` when *yes* needs explaining.
- **Scores: describe the levels in words.**
  The training scales had 5 levels (MOS); scales of 3, 7 and 10 levels were tested in the paper and also work, with somewhat larger errors.
- **Validate on your own data.**
  The training tasks are acoustic scenes, instruments, non-speech sounds, emotion, speaker gender, audio questions, speaker verification, sarcasm, deepfake detection and speech quality (see the [datasets](datasets.md)).
  For other tasks, check the answers on a few labelled examples, and consider [fine-tuning](finetuning.md).

## Limitations

- Questions are in English.
  The audio includes English and Mandarin speech.
- Probabilities are calibrated on the training tasks.
  On new tasks they may be over- or under-confident; fine-tune and [calibrate](finetuning.md#6-calibrating-the-probabilities) if you rely on them.
- The models can be wrong.
  Emotion, sarcasm, gender and speaker answers must not be used to make decisions about individuals.
