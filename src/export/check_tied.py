"""Check whether a checkpoint stores lm_head.weight separately from the embedding, and
whether the two copies are identical (so it is safe to store the embedding once).

Usage (run from the repo root, in the `terse` conda env):
    python -m src.export.check_tied models\\Qwen3-0.6B-Base
"""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def main() -> None:
    d = Path(sys.argv[1])
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    print(f"config tie_word_embeddings = {cfg.get('tie_word_embeddings')}")
    with safe_open(str(d / "model.safetensors"), framework="pt") as f:
        keys = set(f.keys())
        if "lm_head.weight" not in keys:
            print("lm_head.weight is not stored: the head already reuses the embedding.")
            return
        a = f.get_tensor("model.embed_tokens.weight")
        b = f.get_tensor("lm_head.weight")
    same_shape = a.shape == b.shape
    equal = same_shape and torch.equal(a, b)
    maxdiff = float((a.float() - b.float()).abs().max()) if same_shape else float("nan")
    print(f"lm_head.weight is stored separately. shapes equal: {same_shape}, bit-identical: {equal}, max abs diff: {maxdiff}")
    if equal:
        print("Safe to drop lm_head and tie it to the embedding.")
    else:
        print("The copies differ: do NOT tie them without deciding how to handle the difference.")


if __name__ == "__main__":
    main()
