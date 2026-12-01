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
    bigger batch size than would otherwise fit in your GPU's memory.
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
import torch

from model import GPT3Config, GPT3Model

# -----------------------------------------------------------------------------
# Configuration -- edit these before running
# -----------------------------------------------------------------------------
DATA_DIR = "pretrain_data"  # must match OUTPUT_DIR in prepare_pretraining_data.py
CHECKPOINT_PATH = "pretrained_weights.pth"  # where we save/resume progress

# Model size -- GPT-2 "small" (~124M params): 12 transformer blocks, each
# with 12 attention heads, working in a 768-dimensional embedding space,
# able to see up to 1024 tokens of context at once. If you hit out-of-memory
# errors on your GPU, try a smaller tier instead, e.g.
# n_layer=8, n_head=8, n_embd=512, block_size=512 (~50M params).
config = GPT3Config(
    vocab_size=50257,
    block_size=1024,
    n_layer=12,
    n_head=12,
    n_embd=768,
    # Dropout randomly "turns off" some neurons during training, as a defense
    # against overfitting (the model memorizing training data instead of
    # learning generalizable patterns). We set it to 0 here because
    # pretraining data is enormous relative to the model's size -- there's
    # so much varied data that overfitting isn't a realistic risk. Contrast
    # this with train.py's fine-tuning stage, which re-enables dropout
    # (0.1) because Alpaca's ~6M tokens are comparatively tiny.
    dropout=0.0,
)

BATCH_SIZE = 12        # "micro-batch" size: how many (input, target) sequences
                       # we actually run through the model and GPU at once.
                       # This is the number limited by your GPU's VRAM.
GRAD_ACCUM_STEPS = 40  # See the "gradient accumulation" explanation below the
                       # training loop. Effective batch size per optimizer
                       # step = BATCH_SIZE * GRAD_ACCUM_STEPS * block_size
                       # tokens (12 * 40 * 1024 ~= 0.49M tokens/step), which
                       # matches the batch size GPT-2's original training
                       # recipe used.

MAX_STEPS = 600_000    # Number of optimizer steps to run before stopping
                       # automatically. This matches GPT-2's original token
                       # budget (600,000 steps * ~0.49M tokens/step ~= 300B
                       # tokens seen total, including repeats, since
                       # OpenWebText itself is "only" ~9B tokens). Treat this
                       # as a safety ceiling, not a target you must reach --
                       # with a multi-day time budget, you'll likely stop
                       # manually (Ctrl+C) once the validation loss printed
                       # below stops improving meaningfully between checks.
EVAL_INTERVAL = 500    # How often (in optimizer steps) to pause and measure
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
WARMUP_STEPS = 2000        # how many steps to linearly ramp LR up over
WEIGHT_DECAY = 0.1         # mild penalty on large weights, encourages simpler/
                           # more generalizable solutions (standard for AdamW)
GRAD_CLIP = 1.0            # caps how large a single gradient update can be,
                           # as a safety net against rare destabilizing spikes

USE_WANDB = False  # set True after `pip install wandb` + `wandb login` to get
                   # a live, remote loss-curve dashboard instead of only a
                   # local terminal log -- handy for a run that takes days.


def get_batch(split, device):
    """Sample one random batch of (input, target) sequence windows directly
    off the memory-mapped token file on disk -- this is the piece that lets
    us "train on" a dataset far bigger than our RAM.

    split: "train" or "val", selects which .bin file to read from.

    How it works:
      - np.memmap(..., mode="r") opens the file read-only, presenting it as
        a numpy array (`data`) without actually loading its contents into
        RAM yet -- the OS loads small chunks of the file into memory lazily,
        on demand, only for the parts we actually index into below.
      - We pick BATCH_SIZE random starting positions (`ix`) within the file.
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
    ix = torch.randint(len(data) - config.block_size, (BATCH_SIZE,))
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
def estimate_loss(model, device, autocast_ctx):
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
            x, y = get_batch(split, device)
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
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": vars(config),
        "step": step,
        "best_val_loss": best_val_loss,
    }, CHECKPOINT_PATH)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("WARNING: no CUDA GPU detected. Pretraining a 124M-parameter "
              "model on CPU would take an impractical amount of time -- "
              "double check your PyTorch/CUDA install before continuing.")
    print(f"Training on device: {device}")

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
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"] + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"Resumed at step {start_step}, best_val_loss so far: {best_val_loss:.4f}")

    if USE_WANDB:
        import wandb
        wandb.init(project="gpt3-pretrain", config=vars(config))

    print("Starting pretraining loop... (Ctrl+C saves a checkpoint before exiting)")
    t0 = time.time()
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
            # Our GPU can only fit BATCH_SIZE=12 sequences through the model
            # at once, but GPT-2's training recipe calls for a much bigger
            # *effective* batch size (~0.49M tokens). Gradient accumulation
            # is the trick that reconciles these: we run GRAD_ACCUM_STEPS
            # separate small (micro-)batches through the model one after
            # another, and for each one call .backward() to accumulate
            # (literally: add onto) its gradients into the same gradient
            # buffers, WITHOUT calling optimizer.step() in between. Only
            # after all GRAD_ACCUM_STEPS micro-batches have contributed
            # their gradients do we call optimizer.step() once, below,
            # updating the weights using the combined gradient from all of
            # them -- mathematically equivalent to having run one single
            # big batch of size BATCH_SIZE * GRAD_ACCUM_STEPS, just spread
            # out over time to fit in limited GPU memory.
            # We divide the loss by GRAD_ACCUM_STEPS before each .backward()
            # call so that, once all the contributions are added together,
            # the total matches what you'd get from averaging over the full
            # effective batch (rather than summing GRAD_ACCUM_STEPS full-size
            # losses, which would make the gradient far too large).
            for _ in range(GRAD_ACCUM_STEPS):
                x, y = get_batch("train", device)
                with autocast_ctx():
                    _, loss = model(x, targets=y)
                    loss = loss / GRAD_ACCUM_STEPS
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

            # --- Periodic evaluation + checkpointing ---
            if step % EVAL_INTERVAL == 0 or step == MAX_STEPS - 1:
                losses = estimate_loss(model, device, autocast_ctx)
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
