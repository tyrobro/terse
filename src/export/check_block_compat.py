"""Check whether a model's Linear layers can use llama.cpp's ternary types.

TQ1_0 and TQ2_0 store weights in blocks of 256 along the *input* dimension of each
Linear layer. If a layer's input width is not a multiple of 256, llama-quantize
silently falls back to another type (Q4_0) for that tensor, so the "ternary" GGUF
would not really be ternary.

Usage (run from the repo root):
    python -m src.export.check_block_compat HuggingFaceTB/SmolLM2-360M
    python -m src.export.check_block_compat Qwen/Qwen3-0.6B
    python -m src.export.check_block_compat C:\\path\\to\\local\\model_dir

Only config.json is read; no weights are downloaded.
"""
import argparse
import json
import os
import sys


def load_config(model: str) -> dict:
    """Read config.json from a local directory, or download just that file from the Hub."""
    local = os.path.join(model, "config.json")
    if os.path.isdir(model) and os.path.exists(local):
        path = local
    else:
        from huggingface_hub import hf_hub_download  # imported lazily

        path = hf_hub_download(repo_id=model, filename="config.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def linear_shapes(cfg: dict) -> dict:
    """Return {layer_name: (in_features, out_features)} for one transformer block."""
    hidden = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg.get("num_key_value_heads", n_heads)
    head_dim = cfg.get("head_dim") or hidden // n_heads
    return {
        "q_proj": (hidden, n_heads * head_dim),
        "k_proj": (hidden, n_kv * head_dim),
        "v_proj": (hidden, n_kv * head_dim),
        "o_proj": (n_heads * head_dim, hidden),
        "gate_proj": (hidden, inter),
        "up_proj": (hidden, inter),
        "down_proj": (inter, hidden),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="Hub id (e.g. Qwen/Qwen3-0.6B) or a local model directory")
    ap.add_argument("--block", type=int, default=256, help="block size to test (default 256)")
    args = ap.parse_args()

    cfg = load_config(args.model)
    n_layers = cfg["num_hidden_layers"]
    vocab = cfg["vocab_size"]
    hidden = cfg["hidden_size"]
    tied = cfg.get("tie_word_embeddings", False)
    shapes = linear_shapes(cfg)

    print(f"\nModel: {args.model}")
    print(
        f"model_type={cfg.get('model_type')}  layers={n_layers}  hidden={hidden}  "
        f"intermediate={cfg['intermediate_size']}  heads={cfg['num_attention_heads']}  "
        f"kv_heads={cfg.get('num_key_value_heads')}  vocab={vocab}  tied_embeddings={tied}\n"
    )

    print(f"{'layer':<10} {'in':>6} {'out':>6} {'in % ' + str(args.block):>9}  verdict")
    block_params = 0
    ok_params = 0
    failing = []
    for name, (i, o) in shapes.items():
        rem = i % args.block
        ok = rem == 0
        p = i * o * n_layers
        block_params += p
        if ok:
            ok_params += p
        else:
            failing.append(name)
        print(f"{name:<10} {i:>6} {o:>6} {rem:>9}  {'OK' if ok else 'FAILS (falls back to Q4_0)'}")

    embed = vocab * hidden * (1 if tied else 2)
    total = block_params + embed
    print(f"\nTransformer-block Linear params : {block_params / 1e6:8.1f} M")
    print(f"Embedding (+ head if untied)    : {embed / 1e6:8.1f} M  ({100 * embed / total:.1f}% of total)")
    print(f"Block params that are ternary-compatible: {100 * ok_params / block_params:.1f}%")

    print()
    if not failing:
        print("VERDICT: every Linear passes the block check. Ternary TQ1_0/TQ2_0 is possible.")
        print("Still to check separately: bitnet.cpp supports its own list of layouts.")
        return 0
    print(f"VERDICT: {', '.join(failing)} fail the block-{args.block} check.")
    print("A TQ1_0/TQ2_0 GGUF of this model would not be fully ternary.")
    print("Options from the plan: promote a model that passes, or plan a llama.cpp change.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
