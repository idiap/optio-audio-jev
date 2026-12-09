# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""python -m optio.vllm MODEL [--revision REV]: print the `vllm serve` command for an exported Optio model (and, for
an adapter model, prepare the base tokenizer with [OPT]). vLLM's own server returns raw option logits at
POST /pooling; optio-serve MODEL serves the System One API instead, on vLLM too (docs/serving.md)."""
import argparse
import json
import shlex

from . import engine_args


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", help="Hub id or export folder of an Optio model")
    ap.add_argument("--revision")
    a = ap.parse_args(argv)
    cfg, kw = engine_args(a.model, a.revision)
    mm = json.dumps(kw["limit_mm_per_prompt"], separators=(",", ":"))
    cmd = ["vllm", "serve", kw["model"], "--tokenizer", kw["tokenizer"], "--runner", "pooling", "--dtype", kw["dtype"],
           "--max-model-len", str(kw["max_model_len"]), "--limit-mm-per-prompt", mm,
           "--hf-overrides", json.dumps(kw["hf_overrides"], separators=(",", ":")),
           "--served-model-name", cfg.get("name") or a.model.split("/")[-1]]
    print(" ".join(shlex.quote(c) for c in cmd))


if __name__ == "__main__":
    main()
