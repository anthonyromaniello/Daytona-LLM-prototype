"""
Stage 2: pretrain a larger GPT from scratch on general text, using the
train.bin/val.bin files produced by prepare_pretraining_data.py.

This needs a GPU. Unlike train.py (which trains on a small in-memory
Alpaca dataset with a plain, flat learning rate and no special memory
tricks), this script introduces several concepts that matter once you're
training a bigger model on a much bigger dataset:

  - DATA: reads training data by memory-mapping train.bin/val.bin off disk
    (see prepare_pretraining_data.py's docstring for why), so it never needs
    to hold the full, possibly-9-billion-token corpus in RAM.
  - SPEED/MEMORY: uses "mixed precision" (bf16/fp16) so the GPU does more
    math per second and uses less VRAM, at a small, usually-negligible cost
    in numeric precision.
  - EFFECTIVE BATCH SIZE: uses "gradient accumulation" to simulate a much
    bigger batch size than would otherwise fit in your GPU's memory. The
    micro-batch size is found automatically by probing the GPU's free VRAM
    (see gpu_utils.py), so the same script adapts to an 8GB or 24GB card.
  - GRADIENT CHECKPOINTING: trades ~30% extra compute for a large cut in
    activation memory, which is what lets a ~250M-param model train with a
    useful micro-batch on an 8GB RTX 3070.
  - LEARNING RATE: ramps the learning rate up at the start ("warmup") and
    gradually decreases it over the whole run ("cosine decay"), instead of
    using one fixed value the whole time -- this is standard practice for
    training transformers from scratch and meaningfully improves stability.
  - DURABILITY: since a real run here is expected to take days, it saves
    ("checkpoints") its progress to disk periodically and whenever you press
    Ctrl+C, and can resume from exactly where it left off if restarted.

This is a plain, from-scratch training loop (we are not using Hugging
Face's higher-level Trainer class) so every one of the above pieces is
fully visible in the code below, rather than hidden inside a library. It
follows the same overall recipe as Andrej Karpathy's nanoGPT
(https://github.com/karpathy/nanoGPT) -- a well-known, minimal
from-scratch reproduction of GPT-2 -- adapted here to use this repo's own
GPT3Model/GPT3Config from model.py instead of nanoGPT's model code.

Usage:
    python pretrain.py
"""
import math
import os
import time

import numpy as np

import gpu_utils  # import before any CUDA use: sets allocator config
import torch

from checkpoints import PRETRAINED_PATH, build_meta, write_sidecar
from model import MODEL_PRESETS, GPT3Config, GPT3Model

# -----------------------------------------------------------------------------
# Configuration -- edit these before running
# -----------------------------------------------------------------------------
DATA_DIR = "pretrain_data"  # must match OUTPUT_DIR in prepare_pretraining_data.py
CHECKPOINT_PATH = PRETRAINED_PATH  # models/pretrained_weights.pth; save/resume progress

# Model size -- pick one of model.MODEL_PRESETS:
#   "rtx3070"    ~253M params: 16 blocks, 16 heads, 1024-dim, 1024 context.
#                Sized for an 8GB card; needs GRADIENT_CHECKPOINTING = True.
#   "gpt2-small" ~124M params: 12 blocks, 12 heads, 768-dim, 1024 context.
#                About 2x faster per token -- a better choice if you want a
#                well-trained model in days rather than weeks (see TOKEN_BUDGET).
# NOTE: changing the preset makes an existing pretrained_weights.pth
# incompatible (different weight shapes) -- move/delete it first.
MODEL_PRESET = "rtx3070"
GRADIENT_CHECKPOINTING = True  # see GPT3Config in model.py for the tradeoff

config = GPT3Config(
    vocab_size=50257,
    **MODEL_PRESETS[MODEL_PRESET],
    gradient_checkpointing=GRADIENT_CHECKPOINTING,
    # Dropout randomly "turns off" some neurons during training, as a defense
    # against overfitting (the model memorizing training data instead of
    # learning generalizable patterns). We set it to 0 here because
    # pretraining data is enormous relative to the model's size -- there's
    # so much varied data that overfitting isn't a realistic risk. Contrast
    # this with train.py's fine-tuning stage, which re-enables dropout
    # (0.1) because Alpaca's ~6M tokens are comparatively tiny.
    dropout=0.0,
)

BATCH_SIZE = "auto"    # "micro-batch" size: how many (input, target) sequences
                       # we actually run through the model and GPU at once.
                       # This is the number limited by your GPU's VRAM.
                       # "auto" probes the GPU at startup for the largest
                       # size that fits (leaving VRAM_HEADROOM free); set an
                       # int to force a specific value.
MAX_BATCH_SIZE = 64    # upper limit for the "auto" probe
VRAM_HEADROOM = 0.10   # fraction of free VRAM the probe leaves unused, so a
                       # long run doesn't OOM if your desktop/browser grabs
                       # a bit more GPU memory later. Raise if you still OOM.
TOKENS_PER_STEP = 262_144  # Target effective batch per optimizer step, in
                       # tokens (256 sequences of 1024). The gradient
                       # accumulation count is derived from this and the
                       # micro-batch size -- see the "gradient accumulation"
                       # explanation in the training loop. GPT-2 used ~0.5M;
                       # half that is a reasonable single-GPU choice and
                       # halves the wall-clock time per step.

TOKEN_BUDGET = 5_000_000_000  # Total training tokens the LR schedule is laid
                       # out for (~20 tokens per parameter for the rtx3070
                       # preset, the "compute-optimal" ratio). On a 3070,
                       # expect very roughly 2-4.5k tokens/sec for this preset
                       # (an unmeasured estimate: ~2.3 GFLOP/token with
                       # checkpointing, at 25-50% of the card's ~20 TFLOPS
                       # bf16 peak), i.e. ~2-4 weeks for the full budget.
                       # Check the tok/s this script prints after startup:
                       # days = TOKEN_BUDGET / tok_per_sec / 86400. Lower the
                       # budget for a shorter run; the cosine decay then
                       # finishes sooner.
                       # (For gpt2-small, ~2.5B is the equivalent budget.)
MAX_STEPS = TOKEN_BUDGET // TOKENS_PER_STEP  # optimizer steps, derived
EVAL_INTERVAL = 250    # How often (in optimizer steps) to pause and measure
                       # train/validation loss, and possibly save a checkpoint.
EVAL_ITERS = 50        # How many random batches to average together for each
                       # loss measurement -- averaging many batches gives a
                       # much steadier, less noisy number than a single batch.

# --- Learning rate schedule ---
# Why not just use one fixed learning rate the whole time (like train.py
# does)? At the very start of training, the model's weights are random, so
# large updates are relatively safe. But a few steps in, the model has
# already started finding *some* structure, and large, sudden updates can
# throw it badly off course (sometimes visible as the loss suddenly spiking
# to a huge number, or even NaN, and never recovering). Linearly "warming up"
# the learning rate from 0 avoids that. Later, as the model gets closer to
# convergence, cosine-decaying the learning rate back down lets it make
# smaller, more precise refinements instead of overshooting a good solution.
LEARNING_RATE = 6e-4       # peak LR, reached at the end of warmup
MIN_LEARNING_RATE = 6e-5   # floor LR the cosine decay settles at (10% of peak)
WARMUP_STEPS = 700         # how many steps to linearly ramp LR up over
                           # (~180M tokens at TOKENS_PER_STEP)
WEIGHT_DECAY = 0.1         # mild penalty on large weights, encourages simpler/
                           # more generalizable solutions (standard for AdamW)
GRAD_CLIP = 1.0            # caps how large a single gradient update can be,
                           # as a safety net against rare destabilizing spikes

USE_WANDB = False  # set True after `pip install wandb` + `wandb login` to get
                   # a live, remote loss-curve dashboard instead of only a
                   # local terminal log -- handy for a run that takes days.


def get_batch(split, device, batch_size):
    """Sample one random batch of (input, target) sequence windows directly
    off the memory-mapped token file on disk -- this is the piece that lets
    us "train on" a dataset far bigger than our RAM.

    split: "train" or "val", selects which .bin file to read from.

    How it works:
      - np.memmap(..., mode="r") opens the file read-only, presenting it as
        a numpy array (`data`) without actually loading its contents into
        RAM yet -- the OS loads small chunks of the file into memory lazily,
        on demand, only for the parts we actually index into below.
      - We pick batch_size random starting positions (`ix`) within the file.
      - For each starting position `i`, `x` is the block_size tokens
        starting there (the model's input), and `y` is the exact same
        window shifted one token to the right (what the model should
        predict at each position) -- identical in spirit to TextDataset in
        train.py, just reading from a memmap instead of an in-memory tensor.
      - We re-open a fresh memmap on every single call (rather than opening
        it once and reusing it) because of a known issue where, under
        certain conditions, memory used by a long-lived memmap object can
        grow unbounded over a long training run. Re-opening is practically
        free, since the OS still caches the underlying file pages.
      - pin_memory() + non_blocking=True is a GPU-specific performance
        optimization: it lets the CPU-to-GPU data transfer overlap with
        other work instead of blocking the training loop while it happens.
        It has no effect (and isn't used) on CPU.
    """
    filename = os.path.join(DATA_DIR, f"{split}.bin")
    data = np.memmap(filename, dtype=np.uint16, mode="r")
    ix = torch.randint(len(data) - config.block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + config.block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + config.block_size].astype(np.int64)) for i in ix])
    if device == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


def get_lr(step):
    """Compute the learning rate for a given optimizer step number, following
    "linear warmup then cosine decay" -- the standard schedule used to train
    GPT-2/GPT-3 and most transformer models since.

    Phase 1 (step < WARMUP_STEPS): LR rises in a straight line from (close
    to) 0 up to LEARNING_RATE.

    Phase 2 (WARMUP_STEPS <= step <= MAX_STEPS): LR follows a cosine curve
    smoothly down from LEARNING_RATE to MIN_LEARNING_RATE. `decay_ratio`
    goes from 0 (just finished warmup) to 1 (final step); feeding that into
    cos(pi * decay_ratio) traces exactly one half of a cosine wave, which
    conveniently goes from +1 down to -1. Rescaling that from a [-1, 1] range
    to a [0, 1] range (the "0.5 * (1 + ...)" part) gives a smooth multiplier
    we can apply between MIN_LEARNING_RATE and LEARNING_RATE.

    Phase 3 (step > MAX_STEPS): just in case the loop ever runs past
    MAX_STEPS, clamp to the minimum rather than extrapolating the cosine
    curve further (which would start increasing the LR again -- not what
    we want).
    """
    if step < WARMUP_STEPS:
        return LEARNING_RATE * (step + 1) / WARMUP_STEPS
    if step > MAX_STEPS:
        return MIN_LEARNING_RATE
    decay_ratio = (step - WARMUP_STEPS) / (MAX_STEPS - WARMUP_STEPS)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # 1 -> 0
    return MIN_LEARNING_RATE + coeff * (LEARNING_RATE - MIN_LEARNING_RATE)


@torch.no_grad()  # disables gradient tracking for this whole function -- we're
                   # only measuring loss here, not training, so there's no need
                   # to waste memory/compute recording how to backpropagate
def estimate_loss(model, device, autocast_ctx, batch_size):
    """Get a steadier read on how the model is doing by averaging its loss
    over EVAL_ITERS random batches, for both the training set and the held-
    out validation set, rather than trusting any single batch's loss (which
    can swing a lot from batch to batch just by chance).

    Comparing train loss vs. val loss is also the standard way to watch for
    overfitting: if train loss keeps dropping but val loss stops improving
    (or gets worse), the model is starting to memorize training data rather
    than learn generalizable patterns -- a signal to stop training.

    model.eval() / model.train(): these switch layers like Dropout into
    "evaluation mode" (so they don't do anything, since dropout.p=0 here
    they're actually a no-op either way, but this is the correct habit to
    have any time you measure a model's performance rather than train it)
    and then switch back to training mode before returning, so the main
    training loop isn't accidentally left in eval mode.
    """
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(EVAL_ITERS)
        for i in range(EVAL_ITERS):
            x, y = get_batch(split, device, batch_size)
            with autocast_ctx():
                _, loss = model(x, targets=y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def save_checkpoint(model, optimizer, step, best_val_loss):
    """Save everything needed to either (a) resume training later, or
    (b) hand this model off to train.py for fine-tuning:
      - "model": the model's learned weights.
      - "optimizer": AdamW's internal state (per-parameter running
        statistics it uses to adapt each weight's update size). Without
        saving/restoring this too, resuming training would effectively
        restart the optimizer from scratch even though the model weights
        themselves carried over -- usually causing a temporary (sometimes
        large) spike in loss right after resuming.
      - "config": the exact GPT3Config values used here (n_layer, n_head,
        etc.), so train.py can later reconstruct an identical architecture
        before loading these weights into it -- a mismatched architecture
        would fail to load (the saved weight shapes wouldn't match).
      - "step" / "best_val_loss": so a resumed run knows which step number
        to continue from, and what the best validation loss so far was.
    """
    # "meta" (also written to a .json sidecar) describes the checkpoint for
    # the chat app's model picker. A base model continues text rather than
    # following instructions, hence prompt_mode "raw".
    meta = build_meta(vars(config), "raw", preset=MODEL_PRESET, steps=step,
                      best_val_loss=best_val_loss)
    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": vars(config),
        "step": step,
        "best_val_loss": best_val_loss,
        "meta": meta,
    }, CHECKPOINT_PATH)
    write_sidecar(CHECKPOINT_PATH, meta)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("WARNING: no CUDA GPU detected. Pretraining a model this size "
              "on CPU would take an impractical amount of time -- "
              "double check your PyTorch/CUDA install before continuing.")
    else:
        gpu_utils.enable_fast_matmul()
    print(f"Training on device: {device} ({gpu_utils.describe_gpu()})")

    # --- Mixed precision setup ---
    # Normally, PyTorch computes everything in 32-bit floating point
    # (float32). "Mixed precision" means running most of the computation in
    # a lower-precision format instead, which is both faster and uses less
    # GPU memory, since the GPU can process more lower-precision numbers per
    # second and each one takes less memory to store. There are two common
    # lower-precision formats:
    #   - bfloat16 ("bf16"): same exponent range as float32 (so it's very
    #     resistant to the "number too big/small to represent" problems
    #     that can derail training), just less precision in the digits
    #     after the decimal point. Supported on newer GPUs (RTX 30-series/
    #     A100 or newer).
    #   - float16 ("fp16"): supported on essentially all CUDA GPUs, but has
    #     a much smaller representable range, so very small gradient values
    #     can silently "underflow" to zero. To compensate, fp16 training
    #     needs a "gradient scaler" (see below) that temporarily multiplies
    #     the loss by a large number before computing gradients (so they're
    #     less likely to underflow), then divides back out before applying
    #     them.
    # We prefer bf16 when the GPU supports it (simpler, no scaler needed)
    # and fall back to fp16 + GradScaler otherwise.
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    def autocast_ctx():
        # torch.autocast is a context manager: code run inside `with
        # autocast_ctx():` automatically uses the lower-precision dtype for
        # supported operations (mainly matrix multiplications), while still
        # keeping some operations in float32 where precision actually
        # matters (PyTorch decides this automatically). On CPU we disable
        # it entirely -- autocast's CPU support exists but pretraining on
        # CPU isn't practical here anyway (see the warning above).
        if device == "cuda":
            return torch.autocast(device_type="cuda", dtype=amp_dtype)
        return torch.autocast(device_type="cpu", enabled=False)

    # GradScaler rescales gradients to avoid fp16 underflow (see the mixed
    # precision explanation above); it's a no-op (and unnecessary) when
    # using bf16 or running on CPU, which is why `enabled=` is conditional.
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and not use_bf16))

    model = GPT3Model(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: preset '{MODEL_PRESET}', {n_params / 1e6:.0f}M params, "
          f"gradient checkpointing {'on' if config.gradient_checkpointing else 'off'}")
    # AdamW is the standard optimizer for training transformers. betas=(0.9,
    # 0.95) and weight_decay=0.1 are the specific values from GPT-2/GPT-3's
    # published training recipes (the defaults in most libraries are
    # slightly different, e.g. beta2=0.999, which works less well at this
    # model scale).
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95)
    )

    # --- Resume-from-checkpoint logic ---
    # If a checkpoint already exists (e.g. from an earlier run of this
    # script that you Ctrl+C'd, or that finished a batch of EVAL_INTERVAL
    # steps), load it and continue from exactly where it left off, instead
    # of starting over from a freshly randomly-initialized model.
    start_step = 0
    best_val_loss = float("inf")
    if os.path.exists(CHECKPOINT_PATH):
        print(f"Found existing checkpoint at {CHECKPOINT_PATH}, resuming...")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
        arch_keys = ("vocab_size", "block_size", "n_layer", "n_head", "n_embd")
        saved = {k: ckpt["config"][k] for k in arch_keys}
        current = {k: getattr(config, k) for k in arch_keys}
        if saved != current:
            raise SystemExit(
                f"{CHECKPOINT_PATH} was trained with {saved}, but MODEL_PRESET "
                f"'{MODEL_PRESET}' is {current}. Set MODEL_PRESET back to match, "
                f"or move the old checkpoint aside to start a new run."
            )
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"] + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"Resumed at step {start_step}, best_val_loss so far: {best_val_loss:.4f}")

    # --- VRAM-aware batch sizing ---
    # Done after loading any checkpoint, so resumed optimizer state is
    # already on the GPU and counted by the probe.
    if BATCH_SIZE == "auto" and device == "cuda":
        print("Probing GPU for the largest micro-batch that fits...")
        probed = gpu_utils.find_max_micro_batch(
            model, optimizer, config.block_size, config.vocab_size, device,
            autocast_ctx, max_batch=MAX_BATCH_SIZE, headroom=VRAM_HEADROOM,
        )
    elif BATCH_SIZE == "auto":
        probed = 4  # CPU fallback; CPU pretraining isn't realistic anyway
    else:
        probed = int(BATCH_SIZE)
    target_seqs = max(1, TOKENS_PER_STEP // config.block_size)
    batch_size, grad_accum_steps = gpu_utils.plan_batches(probed, target_seqs)
    tokens_per_step = batch_size * grad_accum_steps * config.block_size
    print(f"Micro-batch {batch_size} x {grad_accum_steps} accumulation steps "
          f"= {tokens_per_step:,} tokens per optimizer step "
          f"({MAX_STEPS:,} steps planned)")

    if USE_WANDB:
        import wandb
        wandb.init(project="gpt3-pretrain",
                   config={**vars(config), "batch_size": batch_size,
                           "grad_accum_steps": grad_accum_steps})

    print("Starting pretraining loop... (Ctrl+C saves a checkpoint before exiting)")
    t0 = time.time()
    last_log_time, last_log_step = t0, start_step
    step = start_step
    try:
        for step in range(start_step, MAX_STEPS):
            # Look up this step's learning rate from our warmup/decay
            # schedule, and apply it to the optimizer. PyTorch optimizers
            # store their settings per "param group" (a way of applying
            # different settings to different subsets of parameters, not
            # used here beyond the single default group), so we update the
            # learning rate by writing directly into that structure.
            lr = get_lr(step)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)

            # --- Gradient accumulation ---
            # Our GPU can only fit `batch_size` sequences through the model
            # at once (found by the VRAM probe above), but we want a much
            # bigger *effective* batch (TOKENS_PER_STEP). Gradient accumulation
            # is the trick that reconciles these: we run grad_accum_steps
            # separate small (micro-)batches through the model one after
            # another, and for each one call .backward() to accumulate
            # (literally: add onto) its gradients into the same gradient
            # buffers, WITHOUT calling optimizer.step() in between. Only
            # after all grad_accum_steps micro-batches have contributed
            # their gradients do we call optimizer.step() once, below,
            # updating the weights using the combined gradient from all of
            # them -- mathematically equivalent to having run one single
            # big batch of size batch_size * grad_accum_steps, just spread
            # out over time to fit in limited GPU memory.
            # We divide the loss by grad_accum_steps before each .backward()
            # call so that, once all the contributions are added together,
            # the total matches what you'd get from averaging over the full
            # effective batch (rather than summing grad_accum_steps full-size
            # losses, which would make the gradient far too large).
            for _ in range(grad_accum_steps):
                x, y = get_batch("train", device, batch_size)
                with autocast_ctx():
                    _, loss = model(x, targets=y)
                    loss = loss / grad_accum_steps
                # scaler.scale(loss) multiplies the loss by a large factor
                # before backpropagating (only has an effect when using
                # fp16 -- a no-op under bf16/CPU), to avoid small gradient
                # values underflowing to zero in fp16's limited range.
                scaler.scale(loss).backward()

            # Undo the scaling factor from scaler.scale() above before we
            # measure/clip the gradients' actual magnitude.
            scaler.unscale_(optimizer)
            # Gradient clipping: rescales all gradients together, if needed,
            # so their combined norm (overall "size") never exceeds
            # GRAD_CLIP. This is a safety net against rare steps where the
            # model encounters an unusually extreme batch and produces a
            # huge, destabilizing gradient -- clipping keeps one bad step
            # from throwing off many steps of progress.
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            # scaler.step(optimizer) is (effectively) optimizer.step(), but
            # first checks whether any gradient became "inf" or "NaN" (a
            # sign the fp16 range was exceeded despite scaling) and skips
            # the update for this step if so, rather than corrupting the
            # model with a broken update.
            scaler.step(optimizer)
            # Adjusts the scaling factor for next time: shrinks it if we
            # just saw an inf/NaN (to avoid repeating that), grows it
            # occasionally otherwise (to use as much of fp16's precision as
            # safely possible). No-op under bf16/CPU.
            scaler.update()

            if step % 10 == 0:
                now = time.time()
                if step > start_step:
                    tok_per_sec = tokens_per_step * (step - last_log_step) / (now - last_log_time)
                    print(f"step {step} | loss {loss.item() * grad_accum_steps:.4f} | "
                          f"{tok_per_sec:,.0f} tok/s")
                last_log_time, last_log_step = now, step

            # --- Periodic evaluation + checkpointing ---
            if step % EVAL_INTERVAL == 0 or step == MAX_STEPS - 1:
                losses = estimate_loss(model, device, autocast_ctx, batch_size)
                elapsed = time.time() - t0
                print(
                    f"step {step} | train loss {losses['train']:.4f} | "
                    f"val loss {losses['val']:.4f} | lr {lr:.2e} | {elapsed:.1f}s elapsed"
                )
                if USE_WANDB:
                    wandb.log({"step": step, "train_loss": losses["train"],
                               "val_loss": losses["val"], "lr": lr})

                # Only overwrite the saved checkpoint if validation loss
                # actually improved. This means the checkpoint on disk is
                # always the *best* model seen so far, not just the most
                # recent one -- important because training can sometimes
                # get temporarily worse (e.g. a rough patch of the LR
                # schedule) before improving again, and we don't want to
                # lose a better earlier result by overwriting it with a
                # worse "latest" one.
                if losses["val"] < best_val_loss:
                    best_val_loss = losses["val"]
                    save_checkpoint(model, optimizer, step, best_val_loss)
                    print(f"  -> saved new best checkpoint (val loss {best_val_loss:.4f})")
    except KeyboardInterrupt:
        # Ctrl+C raises this exception. Unlike the periodic save above
        # (which only saves on improvement), we always save here -- the
        # alternative is losing however much progress happened since the
        # last EVAL_INTERVAL checkpoint, which could be a lot of GPU-hours
        # of work on a multi-day run. The tradeoff: this might overwrite a
        # better earlier checkpoint with a slightly worse one if you
        # happen to interrupt mid-way through a rough patch -- acceptable,
        # since you're stopping deliberately and can always inspect the
        # printed loss history to judge if that happened.
        print("\nInterrupted -- saving current state before exiting "
              "(this overwrites the checkpoint even if it isn't the best seen)...")
        save_checkpoint(model, optimizer, step, best_val_loss)
        print(f"Saved to {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
