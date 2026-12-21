"""Build a randomly initialised, absmean-ternarised model for the Phase 0 smoke test.

The model has the same shape as a real one (read from its config), random weights,
and every Linear weight inside the transformer blocks replaced by {-s, 0, +s}
(per-tensor absmean scale s). Embeddings and the output head stay in fp16.
It is for testing converters and runtimes only: speed and format numbers, never quality.

Variants:
  v1  stock architecture (no extra tensors)
  v2  v1 plus an extra RMSNorm weight before the attention output projection
      (self_attn.o_subln.weight) and before the MLP down projection
      (mlp.down_subln.weight): the SubLN placement from BitDistill.

Usage (run from the repo root, in the `terse` conda env):
    python -m src.export.make_smoke_model --config-from models\\Qwen3-0.6B --out models\\smoke\\qwen3_v1 --variant v1
    python -m src.export.make_smoke_model --config-from models\\Qwen3-0.6B --out models\\smoke\\qwen3_v2 --variant v2
"""
import argparse
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM

SIDE_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
]


def absmean_ternarize(w: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """W_q = s * clip(round(W / (s + eps)), -1, 1), with s = mean(|W|)."""
    s = w.abs().mean()
    return torch.clamp(torch.round(w / (s + eps)), -1, 1) * s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-from", required=True, help="local model dir (e.g. models\\Qwen3-0.6B)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", choices=["v1", "v2"], default="v1")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = Path(args.config_from)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = AutoConfig.from_pretrained(src)
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_config(cfg)

    state = {}
    n_tern = 0
    n_tern_params = 0
    for name, p in model.state_dict().items():
        t = p.detach().clone().float()
        # 2-D weights inside the blocks are exactly the Linear layers
        # (norms are 1-D, embeddings and the head are outside ".layers.").
        if ".layers." in name and name.endswith(".weight") and t.ndim == 2:
            t = absmean_ternarize(t)
            t = t.half()
            assert torch.unique(t).numel() <= 3, f"{name} has more than 3 distinct values"
            n_tern += 1
            n_tern_params += t.numel()
        else:
            t = t.half()
        state[name] = t.contiguous()

    if getattr(cfg, "tie_word_embeddings", False):
        state.pop("lm_head.weight", None)  # tied: store the embedding once

    if args.variant == "v2":
        for i in range(cfg.num_hidden_layers):
            o_in = state[f"model.layers.{i}.self_attn.o_proj.weight"].shape[1]
            d_in = state[f"model.layers.{i}.mlp.down_proj.weight"].shape[1]
            state[f"model.layers.{i}.self_attn.o_subln.weight"] = torch.ones(o_in, dtype=torch.float16)
            state[f"model.layers.{i}.mlp.down_subln.weight"] = torch.ones(d_in, dtype=torch.float16)

    save_file(state, str(out / "model.safetensors"), metadata={"format": "pt"})
    for fname in SIDE_FILES:
        if (src / fname).exists():
            shutil.copy(src / fname, out / fname)

    total = sum(t.numel() for t in state.values())
    print(f"Saved {args.variant} model to {out}")
    print(f"  ternarised Linear weights: {n_tern} tensors, {n_tern_params / 1e6:.1f} M params")
    print(f"  total stored params: {total / 1e6:.1f} M, tensors: {len(state)}")


if __name__ == "__main__":
    main()
