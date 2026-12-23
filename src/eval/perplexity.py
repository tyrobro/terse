"""WikiText-2 perplexity that follows llama.cpp's llama-perplexity, so that PyTorch and
GGUF numbers can be compared directly.

Same recipe as llama-perplexity: the tokenised text is cut into non-overlapping windows of
`ctx` tokens; each window is run on its own; only the second half of each window is scored
(the first half is context). With ctx=2048 that is 1023 scored tokens per window.

Usage (run from the repo root, in the `terse` conda env):
    python -m src.eval.perplexity --model models\\Qwen3-0.6B-Base --chunks 20
"""
import argparse
import math
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_TEXT = "data/wikitext-2-raw/wiki.test.raw"


def load_tokens(tokenizer, text_path: str):
    text = Path(text_path).read_text(encoding="utf-8")
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def load_model(path: str, dtype: str = "float32", device: str = "cpu"):
    torch_dtype = getattr(torch, dtype)
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch_dtype)
    except TypeError:  # older transformers versions call it torch_dtype
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch_dtype)
    return model.to(device).eval()


@torch.no_grad()
def evaluate_ppl(model, token_ids, n_ctx: int = 2048, n_chunks: int = -1, log_every: int = 5) -> dict:
    n_chunk_max = len(token_ids) // n_ctx
    n_chunk = n_chunk_max if n_chunks is None or n_chunks < 0 else min(n_chunks, n_chunk_max)
    first = n_ctx // 2
    device = next(model.parameters()).device
    ids = torch.tensor(token_ids, dtype=torch.long)

    nll_sum = 0.0
    nll2_sum = 0.0
    count = 0
    t0 = time.time()
    for i in range(n_chunk):
        window = ids[i * n_ctx : (i + 1) * n_ctx].unsqueeze(0).to(device)
        logits = model(window, use_cache=False).logits[0]  # [n_ctx, vocab]
        # position j predicts token j+1; score positions first .. n_ctx-2
        logp = torch.log_softmax(logits[first : n_ctx - 1].float(), dim=-1)
        targets = window[0, first + 1 : n_ctx]
        nll = -logp.gather(1, targets.unsqueeze(1)).squeeze(1)
        nll_sum += nll.sum().item()
        nll2_sum += (nll**2).sum().item()
        count += nll.numel()
        if log_every and (i + 1) % log_every == 0:
            print(f"  chunk {i + 1}/{n_chunk}  running PPL {math.exp(nll_sum / count):.4f}  ({time.time() - t0:.0f}s)")

    mean = nll_sum / count
    var = nll2_sum / count - mean**2
    ppl = math.exp(mean)
    err = ppl * math.sqrt(var / (count - 1)) if var > 0 and count > 1 else 0.0
    return {"ppl": ppl, "err": err, "chunks": n_chunk, "scored_tokens": count}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local HF model directory")
    ap.add_argument("--text", default=DEFAULT_TEXT)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--chunks", type=int, default=-1, help="number of windows (-1 = whole file)")
    ap.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = load_tokens(tok, args.text)
    print(f"{len(ids)} tokens, {len(ids) // args.ctx} full windows of {args.ctx}")
    model = load_model(args.model, args.dtype, args.device)
    res = evaluate_ppl(model, ids, args.ctx, args.chunks)
    print(f"Final estimate: PPL = {res['ppl']:.4f} +/- {res['err']:.5f}  ({res['chunks']} chunks, {res['scored_tokens']} tokens)")


if __name__ == "__main__":
    main()