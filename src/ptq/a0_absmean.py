"""A0 baseline: naive per-tensor absmean ternarisation of every block Linear, no data, no training.

Evaluates WikiText-2 perplexity and can save the (dequantised) ternary checkpoint so it can be
converted to GGUF and re-evaluated in llama.cpp (the HF-vs-GGUF equivalence check).

Usage (run from the repo root, in the `terse` conda env):
    python -m src.ptq.a0_absmean --model models\\Qwen3-0.6B-Base --chunks 20 --save models\\a0\\qwen3base_a0
"""
import argparse
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

from src.eval.perplexity import DEFAULT_TEXT, evaluate_ppl, load_model, load_tokens
from src.quant.ternary import ternarize_block_linears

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


def save_checkpoint(model, src_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().clone().to(torch.float16).contiguous() for k, v in model.state_dict().items()}
    if getattr(model.config, "tie_word_embeddings", False):
        state.pop("lm_head.weight", None)  # tied: store the embedding once
    save_file(state, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    for fname in SIDE_FILES:
        if (src_dir / fname).exists():
            shutil.copy(src_dir / fname, out_dir / fname)
    print(f"Saved ternary checkpoint to {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", default=DEFAULT_TEXT)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--chunks", type=int, default=-1)
    ap.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--save", default=None, help="directory to save the ternary checkpoint")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = load_tokens(tok, args.text)
    model = load_model(args.model, args.dtype, args.device)

    stats = ternarize_block_linears(model)
    print(
        f"A0: ternarised {stats['tensors']} tensors, {stats['params'] / 1e6:.1f} M params, "
        f"{100 * stats['zero_fraction']:.1f}% of them are zero"
    )
    res = evaluate_ppl(model, ids, args.ctx, args.chunks)
    print(f"Final estimate: PPL = {res['ppl']:.4f} +/- {res['err']:.5f}  ({res['chunks']} chunks, {res['scored_tokens']} tokens)")

    if args.save:
        src = Path(args.model)
        if not src.is_dir():  # a Hub id: fetch only the small config/tokenizer files
            from huggingface_hub import snapshot_download

            src = Path(snapshot_download(args.model, allow_patterns=["*.json", "*.txt", "*.model"]))
        save_checkpoint(model, src, Path(args.save))


if __name__ == "__main__":
    main()
