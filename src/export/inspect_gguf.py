"""Summarise a GGUF file: which quantisation type each tensor really got.

This is how we catch silent fallbacks (for example a "TQ2_0" file where some
layers were stored as Q4_0 because their width is not a multiple of 256).

Usage (run from the repo root, in the `llamacpp` conda env, which has `gguf`):
    python -m src.export.inspect_gguf models\\gguf\\qwen3-0.6b-f16.gguf
"""
import argparse
import os
import re
import sys
from collections import OrderedDict

from gguf import GGUFReader

TERNARY = {"TQ1_0", "TQ2_0"}


def role_of(name: str) -> str:
    """blk.12.attn_q.weight -> attn_q.weight ; everything else unchanged."""
    return re.sub(r"^blk\.\d+\.", "", name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    args = ap.parse_args()

    r = GGUFReader(args.path)
    arch = None
    for key, field in r.fields.items():
        if key == "general.architecture":
            arch = bytes(field.parts[field.data[0]]).decode("utf-8")

    groups = OrderedDict()  # (role, type) -> [count, params, bytes]
    block_lin = {}  # type -> [params, bytes] for 2-D tensors inside blocks
    outside = {}  # type -> [params, bytes] for 2-D tensors outside blocks
    names = set()
    for t in r.tensors:
        ttype = t.tensor_type.name
        names.add(t.name)
        n = int(t.n_elements)
        b = int(t.n_bytes)
        g = groups.setdefault((role_of(t.name), ttype), [0, 0, 0])
        g[0] += 1
        g[1] += n
        g[2] += b
        # llama-quantize writes 4-D shape records ([cols, rows, 1, 1]); count only dims > 1.
        if sum(1 for d in t.shape if int(d) > 1) == 2:
            bucket = block_lin if t.name.startswith("blk.") else outside
            e = bucket.setdefault(ttype, [0, 0])
            e[0] += n
            e[1] += b

    print(f"\nFile: {args.path}")
    print(f"Architecture: {arch}   tensors: {len(r.tensors)}   size: {os.path.getsize(args.path) / 2**20:.1f} MiB\n")
    print(f"{'tensor role':<28}{'type':<8}{'count':>6}{'params (M)':>12}{'MiB':>9}")
    for (role, ttype), (c, n, b) in groups.items():
        print(f"{role:<28}{ttype:<8}{c:>6}{n / 1e6:>12.2f}{b / 2**20:>9.2f}")

    def summarise(title, bucket):
        tot_n = sum(v[0] for v in bucket.values())
        tot_b = sum(v[1] for v in bucket.values())
        print(f"\n{title}")
        for ttype, (n, b) in sorted(bucket.items()):
            share = 100 * n / tot_n if tot_n else 0
            print(f"  {ttype:<8}{n / 1e6:>9.1f} M params  {share:>5.1f}%   {8 * b / n:.3f} bits/weight")
        if tot_n:
            print(f"  total   {tot_n / 1e6:>9.1f} M params  {tot_b / 2**20:>8.1f} MiB  ({8 * tot_b / tot_n:.3f} bits/weight)")

    summarise("Transformer-block 2-D weights (what the plan calls the ternarised layers):", block_lin)
    summarise("2-D weights outside the blocks (embeddings / output head):", outside)

    print("\nChecks:")
    ok = True
    if "output.weight" in names:
        print("  - output.weight is stored separately from token_embd.weight (a second copy if the model ties them).")
    else:
        print("  - no output.weight: the head reuses token_embd.weight (tied).")
    if any(t in block_lin for t in TERNARY):
        non_tern = {k: v for k, v in block_lin.items() if k not in TERNARY and k not in ("F16", "F32", "BF16")}
        if non_tern:
            ok = False
            for k, v in non_tern.items():
                print(f"  - WARNING: {v[0] / 1e6:.1f} M block params are {k}, not ternary (fallback).")
        else:
            print("  - every block weight is ternary (TQ1_0/TQ2_0).")
    else:
        print("  - this file has no TQ1_0/TQ2_0 block weights.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())