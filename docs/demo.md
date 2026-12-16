<!--
SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
SPDX-License-Identifier: Apache-2.0
-->

# The demo page

**▶ [Try the live demo](https://huggingface.co/spaces/sergioburdisso/optio-audio-jev-demo)**: upload a clip or record from your microphone and ask questions about it, right in your browser.

Any Optio server can serve a demo page: add a clip, write your own questions, and see the probability of every answer, without writing any code.
It is the quickest way to get a feel for what the models can do with your own audio.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/demo/demo-decisions-dark.png">
  <img src="../assets/demo/demo-decisions.png" alt="The demo page answering three questions about a street recording">
</picture>

- [Start it](#start-it)
- [1. Add audio](#1-add-audio)
- [2. Write questions](#2-write-questions)
- [3. Read the answers](#3-read-the-answers)
- [Two clips: is it the same speaker?](#two-clips-is-it-the-same-speaker)
- [Free text](#free-text)
- [Sharing questions](#sharing-questions)
- [Example clips for visitors](#example-clips-for-visitors)
- [Putting the demo online](#putting-the-demo-online)
- [Good to know](#good-to-know)

## Start it

```bash
pip install git+https://github.com/idiap/optio-audio-jev
optio-serve idiap/Optio-Qwen2-Audio-7B --port 8000 --demo --generate
```

`--demo` turns the page on; without it, the server offers only the API.
When the server prints `serving Optio-Qwen2-Audio-7B (transformers): API ... demo http://127.0.0.1:8000/ ...`, open `http://127.0.0.1:8000/` in your browser.
The chip at the top right shows the model that answers; the button next to it switches between light and dark.

`--generate` turns on the page's [free-text mode](#free-text); without it, the page offers decisions only.
Free text needs the transformers backend, so with `--generate` the server runs on transformers; without it, it runs on vLLM when vLLM is installed, which answers decisions faster ([vLLM or transformers](serving.md#vllm-or-transformers)).
Any model `optio-serve` can load works, including your own [fine-tuned](finetuning.md) models.

**Server on another machine?**
The server listens only on its own machine by default.
From your computer, forward the port over SSH and open `http://127.0.0.1:8000/` locally:

```bash
ssh -L 8000:127.0.0.1:8000 user@gpu-machine
```

Before exposing it to a network, see [Putting the demo online](#putting-the-demo-online).

## 1. Add audio

**Upload** a file, **drop** one onto the clip box, or **record** from your microphone.
Any format your browser can decode works (wav, flac, mp3, ogg, ...); the page converts it to 16 kHz mono before sending it.
The waveform shows the clip: click it to listen from that point.

Recording needs a secure page: it works on `http://127.0.0.1` / `http://localhost` (also through the SSH tunnel above) and over HTTPS, not on a plain `http://` address of another machine.
This is a browser rule.

**Add clip** adds a second clip, for questions about two recordings (see [Two clips](#two-clips-is-it-the-same-speaker)).

## 2. Write questions

The page opens with three example questions that suit any clip.
Edit them, remove them, or **Add question**.
Each question has a type:

| type | write | answers |
| --- | --- | --- |
| **Choice** | the question, and the options, one per line (at least two) | the chosen option and a probability for every option |
| **Yes / no** | the question, and optionally what *yes* means | yes or no, with P(yes) and P(no) |
| **Rating** | the question, and the levels, lowest first (2 to 10); left empty: *very low … very high* | the expected rating on a 1-to-K scale, and a probability for every level |

The options are yours: any wording and any number of them.
This question has 50:

<p align="center"><img src="../assets/demo/demo-50-options.png" alt="A choice question with 50 options: dog 99.5 %, every other option near 0" width="360"></p>

If something is missing (a choice with one option, a rating with 11 levels, the same option twice), the page says what to fix next to the question before sending anything.
**Ask** (or <kbd>Ctrl</kbd> + <kbd>Enter</kbd>) sends all questions at once; they are answered together, in one request.

The [tips for good questions](usage.md#tips-for-good-questions) apply here too: write the options you actually want to choose between, and make them cover the possibilities.

## 3. Read the answers

Each answer shows the decision, its probability, a **confidence**, and a bar for every option or level, the most likely one highlighted:

![Answers with the confidence explanation](../assets/demo/demo-confidence.png)

- The **bars** are the probabilities.
  They are calibrated, though slightly over-confident: on the test sets of the training tasks, answers given about 80 % were right 74–76 % of the time.
- The **confidence** says how sure the model is of the answer it gives, from 0 (no better than chance) to 1 (certain).
  Hover over it (or tap it) for the definition of each type.
  It is not a probability: chance is 0.
- A **rating** shows the expected value on the scale, e.g. 2.29 on a 1–5 scale, with the probability of each level.

[Reading the answers](usage.md#reading-the-answers) explains both numbers in detail.
**Raw response**, under the answers, shows the exact JSON the server returned, the same as any API client gets.

## Two clips: is it the same speaker?

With two clips, every question is about both recordings together.
The page then offers the speaker-verification question in one click (**Use the same-speaker question**):

![Two clips and the same-speaker question](../assets/demo/demo-two-clips.png)

## Free text

On a server started with `--generate`, **Free text** asks the same model to answer in its own words, through its original language head: a transcription, a caption, an open answer.
Write a prompt or pick one of the suggestions:

![Free-text mode: the same model describing the clip](../assets/demo/demo-free-text.png)

Generation takes longer than a decision, which is a single forward pass: the model writes the answer token by token.
The status line shows how many tokens it wrote and how long it took.

## Sharing questions

**Copy link** puts the current questions (and the number of clips) into a link.
Opening the link fills the page with the same questions, ready for anyone's own audio.
The questions are stored in the part of the link after `#`, which browsers never send to the server; the audio is never part of the link.

This is handy for a question set you use often, or to show someone exactly what you asked.

## Example clips for visitors

To let visitors try the demo without audio of their own, serve a folder of example clips with `--pack`:

```bash
optio-serve idiap/Optio-Qwen2-Audio-7B --port 8000 --demo --pack examples_folder/
```

The files directly inside the folder are available at `http://127.0.0.1:8000/pack/<file>` as downloads, and an `index.html` in the folder is served at `/pack/`, e.g. a page listing the clips with the questions to ask about each.
Share links (above) work well in such a page.

## Putting the demo online

The page has no login of its own.
To share it with others, start the server with limits per visitor ([Limits](serving.md#limits)):

```bash
optio-serve idiap/Optio-Qwen2-Audio-7B --host 0.0.0.0 --demo --generate \
  --max-audio-seconds 120 --max-questions 12 --rate-limit 30 --max-pending 8
```

The page reads `--max-audio-seconds` and `--max-questions` from the server and tells visitors only when a clip is too long or a question is one too many; a visitor over `--rate-limit` is told how many seconds to wait.
On a server started with [API keys](serving.md#access), the page asks for a key once and keeps it for that browser tab.
Microphone recording needs HTTPS, so serve the page through a reverse proxy or a platform that provides it.

## Good to know

- The page is a client of the HTTP API like any other: it sends the same requests as [`examples/api_client.py`](../examples/api_client.py) to `/v1/systemone` (and `/v1/generate`), so whatever you see in the page, you can get from code.
  See [Serving over HTTP](serving.md).
- The server answers one request at a time.
  With several people using one demo, requests wait for each other.
- Qwen2-Audio reads the first 30 s of each clip; Qwen3-Omni reads longer clips.
  Long clips with many questions are answered faster with `optio-serve --prefix-cache`.
- The page is one file served by your server.
  Apart from its web fonts (from Google Fonts), it loads nothing from the internet, and the audio goes only to your server.
