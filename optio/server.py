# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""HTTP server compatible with Jev's System One API (standard library only).

    optio-serve MODEL [--host 127.0.0.1] [--port 8000] [--name NAME] [--generate] [--demo] [--pack DIR]
                      [--backend auto|vllm|transformers] [--quantize fp8]
                      [--max-audio-seconds S] [--max-questions N] [--rate-limit N] [--max-pending N]
                      [--trust-proxy auto|yes|no]

MODEL is a Hub id (e.g. idiap/Optio-Qwen2-Audio-7B), an export folder or a training run folder.
Backends: vllm runs an exported Optio model on vLLM (optio.vllm.OptioVLLM; pip install "optio-audio-jev[vllm]"):
same API and answers, faster; no /v1/generate or --prefix-cache. transformers (optio.OptioModel) runs any model and
can generate text. auto (the default) uses vllm when vLLM is installed, the model runs on it and neither --generate
nor --prefix-cache is given, and transformers otherwise; the start-up line says which one serves.

Endpoints:
  POST /v1/systemone   Jev System One request {"model", "state", "questions", "assets"} -> {"model", "answers",
                       "usage", "warnings", "info"}; 422 {"error": {"code", "message"}} for invalid requests,
                       404 for an unknown model (optio.api.systemone)
  POST /v1/generate    {"model", "state", "assets", "prompt", "max_new_tokens"?} -> {"model", "text", "usage"}: free
                       text from the same backbone through its original LM head (optio.api.generate_request).
                       Off unless the server is started with --generate (403 generation_disabled): free text
                       costs up to MAX_GEN_TOKENS decoding steps per request, far more than a decision
  GET  /v1/models      {"data": [{"id": NAME, "object": "model", "generate": bool, "base_model", "readout"}]};
                       the demo shows the id and hides its free-text mode when "generate" is false
  GET  /               with --demo: browser demo (optio/static/demo.html): upload or record a clip, ask choice /
                       yes-no / rating questions, see the probabilities; it calls /v1/systemone like any client.
                       Off by default, so a deployed server exposes only the API
  GET  /pack/          with --pack DIR: plain files directly inside DIR (e.g. example clips to download)
Audio goes in "assets" ({key: {"type": "audio", "format": "wav"|"flac"|"ogg"|"mp3", "data_base64": ...}}),
referenced from "state" by key, e.g. "state": "clip-1" or ["clip-a", "clip-b"] for two-clip questions.
One request at a time: every model call runs on one worker thread (GPU kernels keep their tuned state per thread;
with a new thread per request, FP8 answers were up to 6x slower). Binds to localhost by default.

Access (off by default): OPTIO_API_KEY (environment variable; several keys comma-separated) makes /v1/* require
"Authorization: Bearer <key>" (401 unauthorized otherwise); the demo page and /pack/ stay open, and the page asks
for a key when the server answers 401.

Limits for a public server (all off by default):
  --max-audio-seconds S  longest clip accepted (422 audio_too_long); /v1/models reports it as "max_audio_seconds",
                         so the demo can check a clip before sending it
  --max-questions N      at most N questions per request (default and maximum MAX_QUESTIONS); /v1/models reports it
                         as "max_questions" when given, and the demo stops adding questions there
Always on: a question whose prompt (audio, question, options) is longer than the model's context (8192 tokens for
Qwen2-Audio, 65536 for Qwen3-Omni) is refused before running (422 prompt_too_long); vLLM refuses prompts longer
than its --max-model-len.
  --rate-limit N         per client, at most N questions per minute (token bucket: up to N at once, refilled at N/60
                         per second); a free-text request counts as GEN_COST questions. Over it: 429 rate_limited
                         with Retry-After. A client is an IP address (IPv6: its /64 block)
  --max-pending N        at most N requests running or waiting for the model, from all clients together; more:
                         503 server_busy with Retry-After
  --trust-proxy          where the client address comes from: no = the connection; yes = X-Forwarded-For;
                         auto (default) = X-Forwarded-For only when the connection comes from a private or
                         loopback address (a reverse proxy, e.g. Hugging Face Spaces), else the connection. In
                         X-Forwarded-For the client is the rightmost public address: the entries to its left can be
                         written by the client itself, those to its right are the proxies'
"""
import argparse
import hmac
import ipaddress
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from .api import MAX_QUESTIONS, OptioModel, generate_request, systemone

MAX_BODY = 200 << 20
GEN_COST = 10  # a free-text request counts as this many questions for --rate-limit (it decodes up to 512 tokens)
BUSY_RETRY = 5  # Retry-After (seconds) of 503 server_busy
DEMO = Path(__file__).parent / "static" / "demo.html"


TYPES = {".html": "text/html; charset=utf-8", ".md": "text/markdown; charset=utf-8", ".json": "application/json",
         ".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".ogg": "audio/ogg"}


def _ip(text):
    try:
        return ipaddress.ip_address(text.strip().strip("[]"))
    except ValueError:
        return None


# addresses a reverse proxy connects from: private networks (RFC 1918, carrier-grade NAT, IPv6 unique local),
# loopback and link-local. Not ipaddress's is_private, which also covers the documentation ranges
INTERNAL = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10",
                                                "fc00::/7")]


def _internal(a):
    return a.is_loopback or a.is_link_local or any(a.version == n.version and a in n for n in INTERNAL)


def client_key(peer, forwarded=None, trust="auto"):
    """The rate-limit key of a request: its client's IP address (IPv6: the /64 block, which one subscriber
    usually holds). peer: the connection's address; forwarded: the X-Forwarded-For header. Pure; unit-tested."""
    a = _ip(peer)
    if forwarded and (trust == "yes" or (trust == "auto" and a is not None and _internal(a))):
        for part in reversed(forwarded.split(",")):
            b = _ip(part)
            if b is None:
                break
            a = b
            if not _internal(b):
                break
    if a is None:
        return str(peer)
    if a.version == 6:
        if a.ipv4_mapped:
            return str(a.ipv4_mapped)
        return str(ipaddress.ip_network(f"{a}/64", strict=False))
    return str(a)


class RateLimiter:
    """A token bucket per client: per_minute tokens at most, refilled at per_minute / 60 per second; a request
    takes its cost in tokens. Thread-safe."""

    def __init__(self, per_minute, clock=time.monotonic):
        self.cap, self.rate, self.clock = float(per_minute), per_minute / 60, clock
        self.buckets, self.lock, self.pruned = {}, threading.Lock(), clock()

    def take(self, key, cost):
        """0 if the request may run (its cost is taken), else the seconds to wait before it can."""
        with self.lock:
            now = self.clock()
            tokens, t = self.buckets.get(key, (self.cap, now))
            tokens = min(self.cap, tokens + (now - t) * self.rate)
            wait = 0 if tokens >= cost else math.ceil((cost - tokens) / self.rate)
            self.buckets[key] = (tokens - cost if not wait else tokens, now)
            if now - self.pruned > 60:  # forget clients whose bucket has refilled
                self.buckets = {k: (n, u) for k, (n, u) in self.buckets.items() if n + (now - u) * self.rate < self.cap}
                self.pruned = now
            return wait


class Pending:
    """Counts the requests running or waiting for the model; enter() is False when max_pending are already in."""

    def __init__(self, max_pending):
        self.max, self.n, self.lock = max_pending, 0, threading.Lock()

    def enter(self):
        with self.lock:
            if self.max and self.n >= self.max:
                return False
            self.n += 1
            return True

    def leave(self):
        with self.lock:
            self.n -= 1


def request_cost(route_name, req):
    """Questions a request counts for --rate-limit: its number of questions, or GEN_COST for free text."""
    if route_name == "generate":
        return GEN_COST
    q = req.get("questions") if isinstance(req, dict) else None
    return max(1, len(q)) if isinstance(q, dict) else 1


def api_keys(value=None):
    """The accepted API keys: OPTIO_API_KEY (or value), comma-separated; empty = no key needed."""
    value = os.environ.get("OPTIO_API_KEY", "") if value is None else value
    return [k.strip() for k in value.split(",") if k.strip()]


def authorized(header, keys):
    """True when no key is needed, or the Authorization header is "Bearer <one of keys>" (constant-time)."""
    if not keys:
        return True
    scheme, _, token = (header or "").partition(" ")
    ok = False
    for k in keys:  # compare with every key, so the time does not tell which one matched
        ok |= scheme.lower() == "bearer" and hmac.compare_digest(token.strip().encode(), k.encode())
    return ok


def make_handler(model, names, pack=None, generate=False, demo=False, max_audio_seconds=None, rate_limit=None,
                 max_pending=None, trust_proxy="auto", max_questions=None, keys=()):
    worker = ThreadPoolExecutor(1, thread_name_prefix="optio-model")  # one request at a time, always one thread
    pack = Path(pack).resolve() if pack else None
    limiter = RateLimiter(rate_limit) if rate_limit else None
    pending = Pending(max_pending)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, body, retry_after=None):
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if retry_after:
                self.send_header("Retry-After", str(int(retry_after)))
            self.end_headers()
            self.wfile.write(data)

        def _file(self, path, download=False):
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", TYPES.get(path.suffix.lower(), "application/octet-stream"))
            self.send_header("Content-Length", str(len(data)))
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
            self.end_headers()
            self.wfile.write(data)

        def _unauthorized(self):
            if authorized(self.headers.get("Authorization"), keys):
                return False
            data = json.dumps({"error": {"code": "unauthorized", "message": "this server needs an API key "
                               "(Authorization: Bearer <key>)"}}).encode()
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("WWW-Authenticate", "Bearer")
            self.end_headers()
            self.wfile.write(data)
            return True

        def do_GET(self):
            path = self.path.split("?", 1)[0].split("#", 1)[0]
            if path in ("/", "/index.html"):
                if demo:
                    return self._file(DEMO)
                return self._send(404, {"error": {"code": "not_found",
                                                  "message": "no demo page on this server (start it with --demo)"}})
            if pack and path.startswith("/pack"):
                name = unquote(path[len("/pack"):].lstrip("/")) or "index.html"
                f = (pack / name).resolve()
                if "/" not in name and f.parent == pack and f.is_file():
                    return self._file(f, download=f.suffix.lower() != ".html")
                return self._send(404, {"error": {"code": "not_found", "message": path}})
            if self.path.rstrip("/") == "/v1/models":
                if self._unauthorized():
                    return
                return self._send(200, {"object": "list",
                                        "data": [{"id": n, "object": "model", "generate": generate,
                                                  **({"max_audio_seconds": max_audio_seconds}
                                                     if max_audio_seconds else {}),
                                                  **({"max_questions": max_questions} if max_questions else {}),
                                                  **(model.describe() if hasattr(model, "describe") else {})}
                                                 for n in names]})
            self._send(404, {"error": {"code": "not_found", "message": self.path}})

        def do_POST(self):
            name = {"/v1/systemone": "systemone", "/v1/generate": "generate"}.get(self.path.rstrip("/"))
            route = {"systemone": systemone, "generate": generate_request}.get(name)
            if route is None:
                return self._send(404, {"error": {"code": "not_found", "message": self.path}})
            if self._unauthorized():
                return
            if route is generate_request and not generate:
                return self._send(403, {"error": {"code": "generation_disabled",
                                                  "message": "free-text generation is not enabled on this server"}})
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return self._send(413, {"error": {"code": "payload_too_large", "message": f"over {MAX_BODY >> 20} MiB"}})
            try:
                req = json.loads(self.rfile.read(n) or b"null")
            except json.JSONDecodeError as e:
                return self._send(422, {"error": {"code": "invalid_json", "message": str(e)}})
            if name == "systemone" and max_questions and request_cost(name, req) > max_questions:
                return self._send(422, {"error": {"code": "invalid_request", "message":
                                  f"at most {max_questions} questions per request on this server"}})
            if limiter:
                cost = request_cost(name, req)
                if cost > limiter.cap:
                    return self._send(422, {"error": {"code": "invalid_request", "message":
                                      f"this server answers at most {int(limiter.cap)} questions per minute per "
                                      f"client; this request counts {cost}"}})
                wait = limiter.take(client_key(self.client_address[0], self.headers.get("X-Forwarded-For"),
                                               trust_proxy), cost)
                if wait:
                    return self._send(429, {"error": {"code": "rate_limited", "message":
                                      f"too many requests from your connection; try again in {wait} s"}}, wait)
            if not pending.enter():
                return self._send(503, {"error": {"code": "server_busy", "message":
                                  "the server is busy; try again in a few seconds"}}, BUSY_RETRY)
            try:
                kw = {"max_questions": max_questions} if name == "systemone" and max_questions else {}
                try:
                    status, body = worker.submit(route, model, req, names, max_audio_seconds, **kw).result()
                except Exception as e:  # noqa: BLE001
                    status, body = 500, {"error": {"code": "internal_error", "message": str(e)}}
            finally:
                pending.leave()
            self._send(status, body)

    return Handler


def choose_backend(a):
    """(backend, why transformers was chosen or None) for the parsed arguments of optio-serve."""
    if a.backend != "auto":
        return a.backend, None
    if a.generate or a.prefix_cache or getattr(a, "quantize", None):
        return "transformers", "--generate, --prefix-cache and --quantize need it"
    from . import vllm
    if not vllm.installed():
        return "transformers", 'vLLM is not installed (pip install "optio-audio-jev[vllm]" serves faster)'
    why = vllm.unsupported(a.model)
    return ("transformers", why) if why else ("vllm", None)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Serve a decision model with Jev's System One API.")
    ap.add_argument("model", help="Hub id, export folder or training run folder")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--name", help="model id clients send (default: the model's name, e.g. Optio-Qwen2-Audio-7B)")
    ap.add_argument("--chunk", type=int, default=OptioModel.chunk,
                    help="questions per forward pass (halved automatically on out-of-memory)")
    ap.add_argument("--prefix-cache", action="store_true",
                    help="encode the clip once per request and reuse it for every question (faster on long clips "
                         "with many questions; probabilities may change slightly)")
    ap.add_argument("--pack", help="directory of files served at /pack/ (e.g. example clips)")
    ap.add_argument("--generate", action="store_true",
                    help="enable POST /v1/generate (free text; costly per request, so off by default)")
    ap.add_argument("--demo", action="store_true", help="also serve the browser demo page at / (off by default)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto",
                    help="auto (default): vllm when vLLM is installed, the model runs on it and neither --generate nor "
                         "--prefix-cache is given, else transformers. vllm: faster (no --generate, --prefix-cache, "
                         "--chunk, --device). transformers: any model, text generation")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9, help="vllm backend: share of GPU memory")
    ap.add_argument("--tensor-parallel-size", type=int, default=1, help="vllm backend: GPUs to split the model over")
    ap.add_argument("--max-model-len", type=int, default=None,
                    help="vllm backend: longest prompt in tokens (default 8192 Qwen2-Audio, 32768 Qwen3-Omni)")
    ap.add_argument("--quantize", choices=["fp8"], help="transformers backend: FP8 weights for the language model, so "
                    "Qwen3-Omni fits one 40 or 48 GB GPU (GPU of compute capability 8.9+, e.g. L4, L40S, "
                    "RTX 4090, H100; PyTorch 2.9+)")
    ap.add_argument("--max-audio-seconds", type=float, help="longest clip accepted, in seconds (default: no limit)")
    ap.add_argument("--max-questions", type=int,
                    help=f"at most N questions per request (default and maximum {MAX_QUESTIONS})")
    ap.add_argument("--rate-limit", type=int,
                    help=f"per client, at most N questions per minute (a free-text request counts {GEN_COST}); "
                         "default: no limit")
    ap.add_argument("--max-pending", type=int,
                    help="at most N requests running or waiting, from all clients (503 beyond); default: no limit")
    ap.add_argument("--trust-proxy", choices=["auto", "yes", "no"], default="auto",
                    help="client address for --rate-limit: auto (default) = X-Forwarded-For when the connection "
                         "comes from a private or loopback address (a reverse proxy), else the connection")
    a = ap.parse_args(argv)
    if a.max_questions is not None and not 1 <= a.max_questions <= MAX_QUESTIONS:
        ap.error(f"--max-questions must be in 1..{MAX_QUESTIONS}")
    a.backend, why = choose_backend(a)
    if why:
        print(f"backend transformers: {why}", flush=True)
    if a.backend == "vllm":
        if a.generate or a.prefix_cache or getattr(a, "quantize", None):
            ap.error("--generate, --prefix-cache and --quantize are not available with --backend vllm")
        from .vllm import OptioVLLM
        kw = {"max_model_len": a.max_model_len} if a.max_model_len else {}
        model = OptioVLLM.from_pretrained(a.model, name=a.name, gpu_memory_utilization=a.gpu_memory_utilization,
                                          tensor_parallel_size=a.tensor_parallel_size, **kw)
    else:
        model = OptioModel.from_pretrained(a.model, device=a.device, name=a.name, quantize=a.quantize)
        model.chunk = max(1, a.chunk)
        model.prefix_cache = a.prefix_cache
    names = [model.name]
    print(f"serving {model.name} ({a.backend}): API http://{a.host}:{a.port}/v1/systemone"
          + (f"  demo http://{a.host}:{a.port}/" if a.demo else "")
          + (f"  pack http://{a.host}:{a.port}/pack/" if a.pack else "")
          + f"  generate {'on' if a.generate else 'off'}  prefix cache {'on' if a.prefix_cache else 'off'}"
          + (f"  quantize {a.quantize}" if a.quantize else ""), flush=True)
    limits = [f"clips up to {a.max_audio_seconds:g} s" if a.max_audio_seconds else "",
              f"{a.max_questions} questions per request" if a.max_questions else "",
              f"{a.rate_limit} questions/min per client (trust proxy: {a.trust_proxy})" if a.rate_limit else "",
              f"{a.max_pending} pending requests" if a.max_pending else ""]
    if any(limits):
        print("limits: " + ", ".join(x for x in limits if x), flush=True)
    keys = api_keys()
    if keys:
        print(f"access: API key required ({len(keys)} key{'s' if len(keys) > 1 else ''} from OPTIO_API_KEY)", flush=True)
    handler = make_handler(model, names, a.pack, a.generate, a.demo, a.max_audio_seconds, a.rate_limit,
                           a.max_pending, a.trust_proxy, a.max_questions, keys)
    ThreadingHTTPServer((a.host, a.port), handler).serve_forever()


if __name__ == "__main__":
    main()
