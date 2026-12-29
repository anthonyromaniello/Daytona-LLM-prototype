import os
import time
import gpu_utils  # import before any CUDA use: sets allocator config
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from datasets import load_dataset
from model import MODEL_PRESETS, GPT3Model, GPT3Config
from checkpoints import MODELS_DIR, PRETRAINED_PATH, build_meta, write_sidecar

# Each run is saved as models/<RUN_NAME>.pth (plus a .json metadata sidecar),
# so earlier runs are kept and can be picked in the chat app. Override with
# the RUN_NAME environment variable; defaults to a timestamp.
RUN_NAME = os.environ.get("RUN_NAME") or time.strftime("alpaca-%Y%m%d-%H%M%S")

# -----------------------------------------------------------------------------
# 1. Dataset & Tokenization Setup
# -----------------------------------------------------------------------------
class TextDataset(Dataset):
    def __init__(self, token_ids, block_size):
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self):
        # Number of overlapping chunks of length block_size
        return len(self.token_ids) - self.block_size

    def __getitem__(self, idx):
        # Input (x) is sequence from idx to idx+block_size
        # Target (y) is the exact same sequence shifted by 1 token to the right
        x = self.token_ids[idx : idx + self.block_size]
        y = self.token_ids[idx + 1 : idx + self.block_size + 1]
        return x, y

def prepare_data(block_size=128, data_fraction="100%"):
    print("Loading instruction dataset from Hugging Face (tatsu-lab/alpaca)...")
    # Alpaca: 52K instruction/response pairs in the Stanford Alpaca prompt
    # format. Unlike a plain story corpus, this teaches the model to answer
    # an instruction instead of just continuing narrative text.
    # License: CC BY-NC 4.0 (research/non-commercial use only).
    dataset = load_dataset("tatsu-lab/alpaca", split=f"train[:{data_fraction}]")

    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    print("Tokenizing instruction/response pairs...")
    # Each example's "text" field is already the full
    # "### Instruction:\n...\n\n### Response:\n..." template. Append the
    # tokenizer's end-of-text token after every example so the model can
    # learn where a response ends (used to stop generation at inference).
    full_text = tokenizer.eos_token.join(dataset["text"]) + tokenizer.eos_token
    tokens = tokenizer.encode(full_text)

    print(f"Total tokens in dataset: {len(tokens):,}")
    return TextDataset(tokens, block_size), tokenizer

# -----------------------------------------------------------------------------
# 2. Training Loop
# -----------------------------------------------------------------------------
def train():
    # Setup Device (Use GPU/MPS if available, fall back to CPU)
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    if device == "cuda":
        gpu_utils.enable_fast_matmul()
    print(f"Training on device: {device} ({gpu_utils.describe_gpu()})")

    # Hyperparameters
    pretrained_checkpoint_path = PRETRAINED_PATH  # from pretrain.py; optional
    resume_from_pretrained = os.path.exists(pretrained_checkpoint_path)

    if resume_from_pretrained:
        # Reuse the exact architecture pretrain.py trained with -- a mismatched
        # block_size/n_layer/etc. here would make the saved weights fail to load.
        print(f"Found {pretrained_checkpoint_path}; fine-tuning on top of it "
              f"instead of training from scratch.")
        pretrained_ckpt = torch.load(pretrained_checkpoint_path, map_location="cpu")
        model_config = pretrained_ckpt["config"]
        block_size = model_config["block_size"]
        # Fine-tuning should nudge the model gently, not overwrite what
        # pretraining learned -- use a noticeably lower LR than pretraining's.
        learning_rate = 5e-5
    else:
        print(f"No {pretrained_checkpoint_path} found; training the small "
              f"model from scratch (see pretrain.py to pretrain first).")
        # 4 blocks, 4 heads, 256-dim, 128 context. Deliberately kept small:
        # Alpaca alone (~6M tokens) is far too little data to train a
        # bigger model from scratch -- use pretrain.py for the bigger presets.
        model_config = dict(vocab_size=50257, **MODEL_PRESETS["tiny"])
        block_size = model_config["block_size"]
        learning_rate = 5e-4

    batch_size = 16    # Effective samples per optimizer step. On CUDA this is
                       # split into micro-batches sized to fit VRAM (see
                       # gpu_utils.find_max_micro_batch) plus gradient
                       # accumulation, so the training math is the same on
                       # any GPU.
    epochs = 1
    data_fraction = "20%"  # Fraction of Alpaca to train on; raise toward "100%"
                           # for better quality if your hardware is fast enough

    # Load Data
    dataset, tokenizer = prepare_data(block_size=block_size, data_fraction=data_fraction)

    # Initialize Model Architecture
    # Fine-tuning re-enables dropout (0.1) even when resuming from a
    # pretrained checkpoint: pretraining used dropout=0 because its dataset
    # is huge, but Alpaca (~6M tokens) is small enough that overfitting is a
    # real risk again during fine-tuning.
    config = GPT3Config(
        vocab_size=model_config["vocab_size"],
        block_size=block_size,
        n_layer=model_config["n_layer"],
        n_head=model_config["n_head"],
        n_embd=model_config["n_embd"],
        dropout=0.1,
        # Only worth its ~30% compute cost for the large pretrained models on
        # a GPU; the tiny from-scratch model has activations to spare.
        gradient_checkpointing=(device == "cuda" and resume_from_pretrained),
    )
    model = GPT3Model(config).to(device)
    if resume_from_pretrained:
        model.load_state_dict(pretrained_ckpt["model"])
        del pretrained_ckpt  # free the CPU copy (includes optimizer state)

    # Optimizer (AdamW is standard for modern Transformers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # Mixed precision on CUDA (see pretrain.py for a full explanation):
    # bf16 on RTX 30-series and newer, fp16 + GradScaler on older cards.
    use_amp = device == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    def autocast_ctx():
        return torch.autocast(device_type="cuda" if use_amp else "cpu",
                              dtype=amp_dtype, enabled=use_amp)

    # VRAM-aware micro-batch: largest that fits, capped at batch_size.
    if device == "cuda":
        print("Probing GPU for the largest micro-batch that fits...")
        probed = gpu_utils.find_max_micro_batch(
            model, optimizer, block_size, config.vocab_size, device,
            autocast_ctx, max_batch=batch_size,
        )
    else:
        probed = batch_size
    micro_batch, grad_accum_steps = gpu_utils.plan_batches(probed, batch_size)
    print(f"Micro-batch {micro_batch} x {grad_accum_steps} accumulation steps "
          f"= {micro_batch * grad_accum_steps} samples per optimizer step")

    dataloader = DataLoader(dataset, batch_size=micro_batch, shuffle=True,
                            drop_last=True, pin_memory=(device == "cuda"))
    steps_per_epoch = len(dataloader) // grad_accum_steps
    print(f"Dataset ready: {len(dataset):,} training windows, "
          f"{steps_per_epoch:,} optimizer steps/epoch")

    model.train()
    print("Starting training loop... (press Ctrl+C at any time to stop early and save progress)")

    save_path = os.path.join(MODELS_DIR, f"{RUN_NAME}.pth")
    if os.path.exists(save_path):
        raise SystemExit(f"{save_path} already exists; choose a different RUN_NAME.")
    steps_done = 0
    last_loss = None
    interrupted = False
    log_interval = 100
    window_start = time.time()
    try:
        for epoch in range(epochs):
            data_iter = iter(dataloader)
            for step in range(steps_per_epoch):
                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                # Gradient accumulation: several micro-batches contribute to
                # one optimizer step (grad_accum_steps is 1 when the whole
                # batch fits in memory at once).
                for _ in range(grad_accum_steps):
                    x, y = next(data_iter)
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)

                    # Forward pass: Compute predictions and Cross-Entropy Loss
                    with autocast_ctx():
                        _, loss = model(x, targets=y)
                        loss = loss / grad_accum_steps

                    # Backward pass: accumulate gradients
                    scaler.scale(loss).backward()
                    step_loss += loss.item()

                # Gradient clipping to prevent exploding gradients
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                scaler.step(optimizer)
                scaler.update()
                steps_done += 1
                last_loss = step_loss

                if step % log_interval == 0:
                    elapsed = time.time() - window_start
                    steps_per_sec = log_interval / elapsed if step > 0 else 1 / elapsed
                    window_start = time.time()
                    print(
                        f"Epoch {epoch+1} | Step {step}/{steps_per_epoch} | "
                        f"Loss: {step_loss:.4f} | {steps_per_sec:.2f} steps/sec"
                    )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving current weights before exiting...")
        interrupted = True

    # -----------------------------------------------------------------------------
    # 3. Save Trained Weights
    # -----------------------------------------------------------------------------
    # Save the architecture alongside the weights so app.py/textGenTest.py
    # can rebuild the right model size (see model.load_trained_model), plus
    # metadata for the chat app's model picker (also written as a sidecar).
    arch = {k: getattr(config, k)
            for k in ("vocab_size", "block_size", "n_layer", "n_head", "n_embd")}
    meta = build_meta(
        arch, "instruct",
        base_checkpoint=pretrained_checkpoint_path if resume_from_pretrained else None,
        dataset="tatsu-lab/alpaca", data_fraction=data_fraction,
        learning_rate=learning_rate, steps=steps_done, final_loss=last_loss,
        interrupted=interrupted,
    )
    os.makedirs(MODELS_DIR, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": arch, "meta": meta}, save_path)
    write_sidecar(save_path, meta)
    print(f"Model weights saved to '{save_path}'")

if __name__ == "__main__":
    train()