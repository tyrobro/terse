"""Ternary quantisation helpers shared by the PTQ baselines (and later by QAT)."""
import torch


def absmean_ternarize(w: torch.Tensor, eps: float = 1e-8):
    """W_q = s * clip(round(W / (s + eps)), -1, 1) with s = mean(|W|) over the whole tensor.

    Returns (W_q, s). W_q takes only the values -s, 0 and +s.
    """
    s = w.abs().mean()
    q = torch.clamp(torch.round(w / (s + eps)), -1, 1)
    return q * s, s


def is_block_linear(name: str, ndim: int) -> bool:
    """True for the 2-D weights inside the transformer blocks (all Linear layers there).

    Norm weights are 1-D; embeddings and the output head live outside ".layers.".
    """
    return ".layers." in name and name.endswith(".weight") and ndim == 2


@torch.no_grad()
def ternarize_block_linears(model) -> dict:
    """Replace, in place, every block Linear weight by its absmean ternarisation."""
    stats = {"tensors": 0, "params": 0, "zeros": 0}
    for name, p in model.named_parameters():
        if not is_block_linear(name, p.ndim):
            continue
        wq, _ = absmean_ternarize(p.data.float())
        assert torch.unique(wq).numel() <= 3, f"{name}: more than 3 distinct values"
        stats["tensors"] += 1
        stats["params"] += wq.numel()
        stats["zeros"] += int((wq == 0).sum().item())
        p.data.copy_(wq.to(p.dtype))
    stats["zero_fraction"] = stats["zeros"] / max(stats["params"], 1)
    return stats
