<!--
SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
SPDX-License-Identifier: Apache-2.0
-->

# Serving over HTTP

`optio-serve` puts a model behind a small HTTP server, so that any program, in any language, can ask it questions about audio.
Requests and answers follow TypeSafe's [System One API](https://docs.typesafe.ai/api/system-one) (`POST /v1/systemone`), extended with audio.
It is the same endpoint that [`transformers serve`](https://huggingface.co/blog/decision) and [llama.cpp](https://huggingface.co/blog/ggml-org/decision-models-in-llamacpp) expose for decision models, so existing System One clients only need a new URL and model name.
It runs the model on [vLLM](https://github.com/vllm-project/vllm) when vLLM is installed, and on transformers otherwise.
It can also serve a browser demo and generate text with the same model.

- [Start a server](#start-a-server)
- [vLLM or transformers](#vllm-or-transformers)
- [Ask a question](#ask-a-question)
- [The request](#the-request)
- [The response](#the-response)
- [Two clips in one question](#two-clips-in-one-question)
- [Generating text](#generating-text)
- [Other endpoints](#other-endpoints)
- [Errors and limits](#errors-and-limits)
- [Differences from the System One API](#differences-from-the-system-one-api)
- [Running it in production](#running-it-in-production)

## Start a server

```bash
pip install "optio-audio-jev[vllm] @ git+https://github.com/idiap/optio-audio-jev"
optio-serve idiap/Optio-Qwen2-Audio-7B --port 8000
```

The first start downloads the model.
When it prints `serving Optio-Qwen2-Audio-7B (vllm): API http://127.0.0.1:8000/v1/systemone ...`, the server is ready.
Without the `[vllm]` extra the same command works and serves on transformers, more slowly ([vLLM or transformers](#vllm-or-transformers)).
By default it serves only the API.
Add `--demo` to also serve a browser demo at `http://127.0.0.1:8000/`: upload or record a clip, write questions, and see the probabilities ([The demo page](demo.md) shows how).

`optio-serve` takes any model `OptioModel` can load: a Hub id, a folder made by `optio-export`, or a training run folder.
Options:

| option | default | what it does |
| --- | --- | --- |
| `--host` | `127.0.0.1` | address to listen on (only this machine by default) |
| `--port` | `8000` | port |
| `--name` | the model's name | the model id clients send in `"model"`, e.g. `--name my-model` |
| `--generate` | off | enable `POST /v1/generate` (text generation, see [below](#generating-text)) |
| `--demo` | off | serve the browser [demo page](demo.md) at `/` |
| `--backend` | `auto` | `vllm`, `transformers`, or `auto`: vLLM when it is installed and can run the model, unless `--generate` or `--prefix-cache` is given |
| `--prefix-cache` | off | transformers only: encode each clip once per request and reuse it for every question. With 12 questions per clip: about 3× faster on Qwen2-Audio; on Qwen3-Omni slightly slower at 30 s, 2.5× faster at 3 min, 4× at 7 min. Probabilities move slightly (Qwen2-Audio up to 0.015, Qwen3-Omni up to 0.11, which can flip an answer close to a tie) |
| `--chunk` | 16 | transformers only: questions per forward pass; halved automatically if the GPU runs out of memory |
| `--pack DIR` | none | serve the files directly inside `DIR` at `/pack/`, e.g. example clips for demo users |
| `--device` | `cuda` | transformers only: device to run on |
| `--gpu-memory-utilization` | 0.9 | vLLM only: share of the GPU's memory vLLM reserves at start |
| `--tensor-parallel-size` | 1 | vLLM only: number of GPUs to split the model over |
| `--max-model-len` | 8192 (Qwen2-Audio), 32768 (Qwen3-Omni) | vLLM only: longest prompt, in tokens; 32768 covers 40 min of audio with up to about 200 short options; Qwen3-Omni reads up to 65536 |
| `--quantize fp8` | off | transformers only: FP8 weights for the language model; Qwen3-Omni then fits one 40 or 48 GB GPU, but runs slower ([Using the models](usage.md#speed-and-memory)) |
| `--max-audio-seconds S` | no limit | longest clip accepted, in seconds; longer clips get `audio_too_long` |
| `--max-questions N` | 128 | at most N questions per request |
| `--rate-limit N` | no limit | per client, at most N questions per minute; a free-text request counts as 10 |
| `--max-pending N` | no limit | at most N requests running or waiting, from all clients together; more get `server_busy` |
| `--trust-proxy` | `auto` | where `--rate-limit` reads the client's address ([Limits](#limits)) |

The GPU requirements are those of [Using the models](usage.md#requirements).
On vLLM, Optio-Qwen3-Omni-30B-A3B needs one 80 GB GPU (we tested it on an H100).
On transformers, `OPTIO_DEVICE_MAP=balanced`, set before starting the server, spreads a model over several GPUs.

## vLLM or transformers

The two backends give the same API and the same answers, up to bf16 rounding.

| | vLLM (default when installed) | transformers |
| --- | --- | --- |
| install | `pip install "optio-audio-jev[vllm] @ git+https://github.com/idiap/optio-audio-jev"` (vLLM 0.34) | included |
| time per request, one H100 (1-2 clips of 4-15 s, 1-3 questions) | 0.05 s (Qwen2-Audio), 0.07 s (Qwen3-Omni); with many requests at once, 0.03 s and 0.01 s each | 0.08 s (Qwen2-Audio), 0.29 s (Qwen3-Omni) |
| text generation (`--generate`) | no | yes |
| models | the released models and folders made by `optio-export` | also training run folders and the Jev head baseline |
| GPU memory | reserves 90 % of the GPU at start (`--gpu-memory-utilization`) | what the model needs ([Requirements](usage.md#requirements)) |

vLLM brings its own PyTorch version, so install it in a separate environment from the exact versions of `requirements.txt` used for training.
`optio-serve` picks vLLM when it can, and prints why when it does not, e.g. `backend transformers: --generate and --prefix-cache need it`.
`--backend transformers` forces transformers.

To use vLLM's own server instead (its OpenAI-style API, raw option logits at `POST /pooling`, not the System One API), print the matching command with:

```bash
python -m optio.vllm idiap/Optio-Qwen2-Audio-7B
```

## Ask a question

From Python, with the client in [`examples/api_client.py`](../examples/api_client.py) (standard library only):

```bash
python examples/api_client.py clip.wav --url http://127.0.0.1:8000
```

From the shell, with `curl`.
The audio travels inside the JSON as base64:

```bash
cat > request.json <<EOF
{
  "model": "Optio-Qwen2-Audio-7B",
  "state": "clip",
  "assets": {"clip": {"type": "audio", "format": "wav", "data_base64": "$(base64 -w0 clip.wav)"}},
  "questions": {
    "scene":   {"type": "choice", "instructions": "Where was this recorded?",
                "criteria": ["on a street", "in a park", "inside a bus", "in a cafe"]},
    "traffic": {"type": "noul", "instructions": "Can you hear traffic?"},
    "quality": {"type": "score", "instructions": "How good is the audio quality?",
                "criteria": ["bad", "poor", "fair", "good", "excellent"], "range": [1, 5]}
  }
}
EOF
curl -s http://127.0.0.1:8000/v1/systemone -H 'Content-Type: application/json' -d @request.json
```

For a street recording, the server answers:

```json
{"model": "Optio-Qwen2-Audio-7B",
 "answers": {
  "scene":   {"type": "choice", "choice": "on a street", "confidence": 0.998,
              "probabilities": {"on a street": 0.9985, "in a park": 0.0014, "inside a bus": 0.0001, "in a cafe": 0.0001}},
  "traffic": {"type": "noul", "noul": 0.9754, "confidence": 0.9507},
  "quality": {"type": "score", "score": 1.4379, "value": 2.4379, "range": [1, 5], "confidence": 0.429,
              "legend": {"0": "bad", "1": "poor", "2": "fair", "3": "good", "4": "excellent"},
              "probabilities": {"0": 0.1237, "1": 0.4166, "2": 0.3679, "3": 0.0819, "4": 0.0099}}},
 "usage": {"input_tokens": 981, "output_tokens": 0},
 "warnings": [],
 "info": []}
```

## The request

| field | required | what it is |
| --- | --- | --- |
| `model` | yes | the model id, as listed by `GET /v1/models` |
| `state` | yes | the audio the questions are about: the key of an asset, or a list of keys for questions about several clips |
| `assets` | yes | the audio files: `{key: {"type": "audio", "format": "wav", "data_base64": "..."}}`; formats `wav`, `flac`, `ogg`, `mp3` |
| `questions` | yes | the questions, keyed by a name you choose: `{name: {"type", "instructions", "criteria"}}` |

The questions are those of the Python API: `choice`, `noul` (yes / no) and `score`, with their `criteria` written the same way.
[Asking questions](usage.md#asking-questions) describes them, with examples.

Audio of any sampling rate is resampled to 16 kHz, and stereo is mixed down to mono.
Qwen2-Audio reads the first 30 s of each clip; Qwen3-Omni reads longer clips.

## The response

```json
{"model": "Optio-Qwen2-Audio-7B",
 "answers": {"<name>": {"type": "choice", "choice": "...", "confidence": 0.0, "probabilities": {...}}, ...},
 "usage": {"input_tokens": 0, "output_tokens": 0},
 "warnings": [],
 "info": []}
```

- `answers` has one entry per question, under the name you gave it.
  Each type's fields (`choice`, `noul`, `score`, `value`, `probabilities`, `confidence`, ...) are explained in [Reading the answers](usage.md#reading-the-answers).
- `usage.input_tokens` counts the prompt tokens of all questions; `output_tokens` is always 0, because no text is generated.
- `warnings` lists anything that may make an answer wrong; `info` lists defaults the server applied, e.g. the `[1, K]` range of a score question sent without `range`.

## Two clips in one question

Questions such as "is the same person speaking?" need two recordings.
Send both as assets and list their keys in `state`, in order:

```json
{"model": "Optio-Qwen2-Audio-7B",
 "state": ["enrol", "test"],
 "assets": {"enrol": {"type": "audio", "format": "wav", "data_base64": "..."},
            "test":  {"type": "audio", "format": "wav", "data_base64": "..."}},
 "questions": {"same": {"type": "noul", "instructions": "Is the same person speaking in both recordings?"}}}
```

For two recordings of different people:

```json
{"model": "Optio-Qwen2-Audio-7B",
 "answers": {"same": {"type": "noul", "noul": 0.1821, "confidence": 0.6359}},
 "usage": {"input_tokens": 269, "output_tokens": 0}, "warnings": [], "info": []}
```

Every asset you send must be referenced in `state`.

## Generating text

Started with `--generate`, the server also answers open requests with text from the model's original language head, such as transcriptions or captions:

```bash
optio-serve idiap/Optio-Qwen2-Audio-7B --port 8000 --generate
```

Text generation runs on transformers: with `--generate`, the server uses it even when vLLM is installed.

```json
POST /v1/generate
{"model": "Optio-Qwen2-Audio-7B", "state": "clip",
 "assets": {"clip": {"type": "audio", "format": "wav", "data_base64": "..."}},
 "prompt": "Describe this audio in one sentence.", "max_new_tokens": 64}
```

```json
{"model": "Optio-Qwen2-Audio-7B", "text": "A car is approaching and then passing by quickly on a street.",
 "usage": {"input_tokens": 284, "output_tokens": 13}, "info": []}
```

`max_new_tokens` is optional (default 256, at most 512).
Decoding is greedy.
Generation is off by default because one request can cost hundreds of decoding steps, far more than a decision, which is a single forward pass.

## Other endpoints

| endpoint | what it returns |
| --- | --- |
| `GET /v1/models` | the model served: `{"object": "list", "data": [{"id", "object": "model", "generate", "readout", "base_model"}]}` (plus `temperature` when the model was [calibrated](finetuning.md#6-calibrating-the-probabilities)) |
| `GET /` | with `--demo`, the browser demo, which calls `/v1/systemone` like any client |
| `GET /pack/<file>` | with `--pack DIR`, a file of `DIR` as a download |

For example, from a server started with `--generate`:

```json
{"object": "list", "data": [{"id": "Optio-Qwen2-Audio-7B", "object": "model", "generate": true, "readout": "Optio",
                             "base_model": "Qwen/Qwen2-Audio-7B-Instruct"}]}
```

## Errors and limits

Errors come back as `{"error": {"code": "...", "message": "..."}}`, with a message that says what to fix:

| HTTP status | `code` | when |
| --- | --- | --- |
| 422 | `invalid_request` | a missing field, an unknown question type, a score with fewer than 2 or more than 10 levels, more than 128 questions, an asset not referenced in `state`, ... |
| 422 | `audio_required` | `state` references no audio asset |
| 422 | `invalid_asset` / `unsupported_asset` | audio that is not valid base64, cannot be decoded, is over 32 MiB, or is not `wav` / `flac` / `ogg` / `mp3` |
| 422 | `unsupported_input` | the request has `images` |
| 422 | `invalid_json` | the body is not valid JSON |
| 401 | `unauthorized` | a missing or wrong API key, on a server started with `OPTIO_API_KEY` ([Access](#access)) |
| 404 | `model_not_found` | `model` is not the id of the served model |
| 403 | `generation_disabled` | `POST /v1/generate` on a server started without `--generate` |
| 422 | `audio_too_long` | a clip longer than `--max-audio-seconds` |
| 422 | `prompt_too_long` | a question whose prompt (audio, question and options) is longer than the model reads: 8,192 tokens for Qwen2-Audio, 65,536 for Qwen3-Omni (40 min of audio is about 31,000) |
| 413 | `payload_too_large` | a request body over 200 MiB |
| 429 | `rate_limited` | more questions than `--rate-limit` allows; the `Retry-After` header says how many seconds to wait |
| 503 | `server_busy` | `--max-pending` requests are already running or waiting; retry after `Retry-After` seconds |

For example, a score question with a single level:

```json
{"model": "Optio-Qwen2-Audio-7B", "state": "clip", "assets": {"clip": {...}},
 "questions": {"q": {"type": "score", "instructions": "Rate it", "criteria": ["only one level"]}}}
```

is answered with HTTP 422:

```json
{"error": {"code": "invalid_request", "message": "q: score needs 2..10 levels, got 1"}}
```

## Differences from the System One API

The server follows the [System One API](https://docs.typesafe.ai/api/system-one), with these differences, all because Optio decides about audio:

- **Audio assets.**
  The System One API takes text and images; here the state is audio, sent in `assets` with `"type": "audio"` (the same fields as image assets).
  Text in `state` around the asset keys is not used, and `info` says so.
  Images are not supported.
- **Confidence for yes / no.**
  Yes / no answers also carry a `confidence` (|P(yes) − P(no)|), like choice and score answers.
- **Text generation** (`/v1/generate`) is an addition of this server.

## Running it in production

By default the server is open and unlimited, which suits a server on your own machine.
Before running it for others, consider the points below.

### Throughput

- Serve on **vLLM** (`pip install "optio-audio-jev[vllm] @ ..."`), the default when it is installed: it is the faster backend.
- The server handles **one request at a time**: requests wait for the model in turn.
  All questions of a request share one batch, so send the questions about one clip together rather than one per request.
  For more throughput, run several servers (one per GPU) behind a load balancer.
- Clients see the model under the id given by `--name`, so you can replace the model behind a server without changing the clients.

### Access

The server listens on `127.0.0.1` by default; `--host 0.0.0.0` makes it reachable from other machines.
To restrict who can use it, set one or more API keys (comma-separated) before starting it:

```bash
export OPTIO_API_KEY=key-for-app-a,key-for-app-b
optio-serve idiap/Optio-Qwen2-Audio-7B --host 0.0.0.0
```

- Every request to `/v1/...` must then send `Authorization: Bearer <key>`; others get HTTP 401 `unauthorized`.
  Give each application its own key, so you can revoke one without touching the others.
- The keys travel in every request: serve over HTTPS, for example behind a reverse proxy (nginx, Caddy) or on a platform that provides it.
- For user accounts or single sign-on, put the server behind a reverse proxy that handles them.

### Limits

Limits keep a shared server responsive for every client.
All are off by default:

```bash
optio-serve idiap/Optio-Qwen2-Audio-7B --host 0.0.0.0 \
  --max-audio-seconds 600 --max-questions 32 --rate-limit 120 --max-pending 16
```

- `--max-audio-seconds` caps the length of each clip, which is what drives GPU time.
- `--max-questions` caps the questions of one request: the server answers one request at a time, so one large request makes every other client wait.
- Options are not capped; a prompt longer than the model reads is always refused (`prompt_too_long`).
- `--rate-limit` gives each client a budget of questions per minute: up to N at once, then N/60 more every second, so that no client can take the server for itself.
  A client is an IP address (for IPv6, its /64 block), so people sharing one address (a university, a company) share one budget: keep N generous.
- `--max-pending` protects the server as a whole, whatever the number of addresses requests come from.
- Behind a reverse proxy (nginx, Hugging Face Spaces, a cloud load balancer), every request comes from the proxy, and the client's address is in the `X-Forwarded-For` header.
  With `--trust-proxy auto` (the default), the server reads that header only when the connection comes from a private or local address, as a proxy's does, and takes the rightmost public address in it: entries to its left can be written by the client itself.
  `--trust-proxy yes` always reads the header (a proxy on a public address); `no` never does.
