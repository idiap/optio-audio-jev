# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""HTTP server compatible with Jev's System One API (standard library only).

    optio-serve MODEL [--host 127.0.0.1] [--port 8000] [--name NAME] [--generate] [--demo] [--pack DIR]
                      [--backend auto|vllm|transformers]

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
One request at a time (a lock around the model). Binds to localhost by default: put a reverse proxy with
authentication in front of it before exposing it on a network.
"""
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from .api import OptioModel, generate_request, systemone

MAX_BODY = 200 << 20
DEMO = Path(__file__).parent / "static" / "demo.html"


TYPES = {".html": "text/html; charset=utf-8", ".md": "text/markdown; charset=utf-8", ".json": "application/json",
         ".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".ogg": "audio/ogg"}


def make_handler(model, names, pack=None, generate=False, demo=False):
    lock = threading.Lock()
    pack = Path(pack).resolve() if pack else None

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, body):
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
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
                return self._send(200, {"object": "list",
                                        "data": [{"id": n, "object": "model", "generate": generate,
                                                  **(model.describe() if hasattr(model, "describe") else {})}
                                                 for n in names]})
            self._send(404, {"error": {"code": "not_found", "message": self.path}})

        def do_POST(self):
            route = {"/v1/systemone": systemone, "/v1/generate": generate_request}.get(self.path.rstrip("/"))
            if route is None:
                return self._send(404, {"error": {"code": "not_found", "message": self.path}})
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
            with lock:
                try:
                    status, body = route(model, req, names)
                except Exception as e:  # noqa: BLE001
                    status, body = 500, {"error": {"code": "internal_error", "message": str(e)}}
            self._send(status, body)

    return Handler


def choose_backend(a):
    """(backend, why transformers was chosen or None) for the parsed arguments of optio-serve."""
    if a.backend != "auto":
        return a.backend, None
    if a.generate or a.prefix_cache:
        return "transformers", "--generate and --prefix-cache need it"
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
    a = ap.parse_args(argv)
    a.backend, why = choose_backend(a)
    if why:
        print(f"backend transformers: {why}", flush=True)
    if a.backend == "vllm":
        if a.generate or a.prefix_cache:
            ap.error("--generate and --prefix-cache are not available with --backend vllm")
        from .vllm import OptioVLLM
        kw = {"max_model_len": a.max_model_len} if a.max_model_len else {}
        model = OptioVLLM.from_pretrained(a.model, name=a.name, gpu_memory_utilization=a.gpu_memory_utilization,
                                          tensor_parallel_size=a.tensor_parallel_size, **kw)
    else:
        model = OptioModel.from_pretrained(a.model, device=a.device, name=a.name)
        model.chunk = max(1, a.chunk)
        model.prefix_cache = a.prefix_cache
    names = [model.name]
    print(f"serving {model.name} ({a.backend}): API http://{a.host}:{a.port}/v1/systemone"
          + (f"  demo http://{a.host}:{a.port}/" if a.demo else "")
          + (f"  pack http://{a.host}:{a.port}/pack/" if a.pack else "")
          + f"  generate {'on' if a.generate else 'off'}  prefix cache {'on' if a.prefix_cache else 'off'}", flush=True)
    ThreadingHTTPServer((a.host, a.port), make_handler(model, names, a.pack, a.generate, a.demo)).serve_forever()


if __name__ == "__main__":
    main()
