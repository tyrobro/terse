"""Needle-in-a-haystack probe at 512, 1024 and 2048 tokens.

A one-sentence "needle" (a secret code attached to a colour) is inserted at a chosen depth
into filler text taken from WikiText-2 (train split); the prompt ends with a question and the
start of the answer. A response is correct if it contains the 5-digit code. Chance is ~0.

Usage (run from the repo root; needs data/wikitext-2-raw from the earlier step):
    python -m src.eval.needle_probe --model Qwen/Qwen3-0.6B-Base --device cuda \\
        --out results/raw/probe_needle_qwen3base.json
"""
import argparse
import json
import random
import time
from pathlib import Path

LENGTHS = [512, 1024, 2048]
DEPTHS = [0.1, 0.5, 0.9]
COLORS = ["red", "blue", "green", "yellow", "purple", "orange", "silver", "golden", "black", "white"]
DEFAULT_TEXT = "data/wikitext-2-raw/wiki.train.raw"
SEED = 4321


def load_pool(path: str):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if len(ln.strip()) > 80 and not ln.strip().startswith("=")]


def build_item(tok, pool, length, depth, rng):
    code = str(rng.randint(10000, 99999))
    color = rng.choice(COLORS)
    needle = f" The secret code for the {color} vault is {code}. "
    question = f"\n\nQuestion: What is the secret code for the {color} vault?\nAnswer: The secret code for the {color} vault is"
    overhead = len(tok(needle + question, add_special_tokens=False)["input_ids"])
    budget = length - overhead - 4
    ids, i = [], rng.randrange(len(pool))
    while len(ids) < budget:
        ids += tok(" " + pool[i % len(pool)], add_special_tokens=False)["input_ids"]
        i += 1
    ids = ids[:budget]
    cut = int(depth * len(ids))
    prompt = tok.decode(ids[:cut]) + needle + tok.decode(ids[cut:]) + question
    return {"length": length, "depth": depth, "code": code, "prompt": prompt}


def build_items(tok, pool, per_cell, seed=SEED):
    rng = random.Random(seed)
    return [build_item(tok, pool, L, d, rng) for L in LENGTHS for d in DEPTHS for _ in range(per_cell)]


def score(items, outputs):
    cells, by_len, by_depth = {}, {}, {}
    for it, out in zip(items, outputs):
        ok = float(it["code"] in out)
        cells.setdefault(f"{it['length']}@{it['depth']}", []).append(ok)
        by_len.setdefault(str(it["length"]), []).append(ok)
        by_depth.setdefault(str(it["depth"]), []).append(ok)

    def m(d):
        return {k: sum(v) / len(v) for k, v in d.items()}

    allv = [x for v in cells.values() for x in v]
    return {"overall": sum(allv) / len(allv), "by_length": m(by_len), "by_depth": m(by_depth), "by_cell": m(cells)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    ap.add_argument("--text", default=DEFAULT_TEXT)
    ap.add_argument("--per-cell", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = getattr(torch, args.dtype)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model = model.to(args.device).eval()

    items = build_items(tok, load_pool(args.text), args.per_cell)
    t0, outputs = time.time(), []
    for i in range(0, len(items), args.batch):
        enc = tok([it["prompt"] for it in items[i : i + args.batch]], return_tensors="pt", padding=True).to(args.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=tok.pad_token_id)
        outputs += [tok.decode(r, skip_special_tokens=True) for r in g[:, enc["input_ids"].shape[1] :]]
    res = score(items, outputs)
    res["config"] = {"model": args.model, "dtype": args.dtype, "items": len(items), "seed": SEED,
                     "seconds": round(time.time() - t0)}
    print(f"overall {100 * res['overall']:.1f}")
    for k, v in res["by_length"].items():
        print(f"  length {k:>5}: {100 * v:5.1f}")
    for k, v in res["by_depth"].items():
        print(f"  depth  {k:>5}: {100 * v:5.1f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
