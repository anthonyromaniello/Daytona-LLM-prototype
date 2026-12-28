"""VRAM-aware helpers shared by pretrain.py and train.py.

The core problem: how many sequences (the "micro-batch") can go through the
GPU at once depends on the model size, context length, precision, gradient
checkpointing, and how much VRAM other programs (e.g. your desktop) are
already using. Rather than guessing from a formula, find_max_micro_batch()
actually runs forward+backward passes at increasing batch sizes and keeps
the largest one that fits with some headroom. Gradient accumulation then
makes up the difference to the effective batch size you asked for.
"""
import math
import os

# Must be set before CUDA is initialized. Lets PyTorch's allocator grow
# memory segments instead of fragmenting them, which matters a lot when
# running close to the limit of an 8GB card.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch


def enable_fast_matmul():
    """Allow TF32 for any remaining fp32 matmuls on Ampere+ (RTX 30xx)."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def describe_gpu():
    if not torch.cuda.is_available():
        return "no CUDA GPU"
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    return (f"{props.name} | {total / 2**30:.1f} GiB total, "
            f"{free / 2**30:.1f} GiB free")


def _try_batch(model, batch_size, block_size, vocab_size, device, autocast_ctx):
    """Run one forward+backward at this batch size; return peak bytes reserved."""
    torch.cuda.reset_peak_memory_stats()
    x = torch.randint(0, vocab_size, (batch_size, block_size), device=device)
    y = torch.randint(0, vocab_size, (batch_size, block_size), device=device)
    with autocast_ctx():
        _, loss = model(x, targets=y)
    loss.backward()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_reserved()


def find_max_micro_batch(model, optimizer, block_size, vocab_size, device,
                         autocast_ctx, max_batch=64, headroom=0.10):
    """Return the largest micro-batch size that fits in VRAM.

    - Probes with real forward/backward passes in training mode, so gradient
      checkpointing, mixed precision, and the attention kernel are all
      accounted for exactly.
    - AdamW allocates its state (2 fp32 tensors per parameter) lazily on the
      first optimizer.step(). If that hasn't happened yet (fresh run), an
      equal-sized placeholder is allocated during probing so the batch size
      found still fits once the optimizer state exists. When resuming, the
      loaded optimizer state is already on the GPU and counted naturally.
    - `headroom` keeps a fraction of the free VRAM unused, to absorb
      fragmentation and other programs' usage fluctuating during a long run.
    """
    if device != "cuda":
        raise ValueError("find_max_micro_batch only makes sense on CUDA")

    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()

    placeholder = None
    if len(optimizer.state) == 0:
        n_bytes = 2 * sum(p.numel() * p.element_size()
                          for p in model.parameters() if p.requires_grad)
        placeholder = torch.empty(n_bytes, dtype=torch.uint8, device=device)

    free, _ = torch.cuda.mem_get_info()
    budget = torch.cuda.memory_reserved() + free * (1.0 - headroom)

    def fits(bs):
        try:
            peak = _try_batch(model, bs, block_size, vocab_size, device, autocast_ctx)
            ok = peak <= budget
        except torch.cuda.OutOfMemoryError:
            ok = False
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        return ok

    # Exponential search for an upper bound, then binary search inside it.
    good, bad = 0, None
    bs = 1
    while bs <= max_batch:
        if fits(bs):
            good = bs
            bs *= 2
        else:
            bad = bs
            break
    if bad is not None:
        lo, hi = good, bad
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if fits(mid):
                lo = mid
            else:
                hi = mid
        good = lo

    del placeholder
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    model.train(was_training)

    if good == 0:
        raise RuntimeError(
            "Even a micro-batch of 1 does not fit in VRAM. Enable gradient "
            "checkpointing, pick a smaller model preset, or reduce block_size."
        )
    return good


def plan_batches(micro_batch, target_batch):
    """Split a target effective batch (in sequences) into micro-batch x accum.

    Returns (micro_batch, grad_accum_steps). The micro-batch is capped at the
    target, and accumulation is rounded up so the effective batch is never
    smaller than requested.
    """
    micro_batch = max(1, min(micro_batch, target_batch))
    return micro_batch, math.ceil(target_batch / micro_batch)
