import os
import time
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from datasets import load_dataset
from model import GPT3Model, GPT3Config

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
    print(f"Training on device: {device}")

    # Hyperparameters
    pretrained_checkpoint_path = "pretrained_weights.pth"  # from pretrain.py; optional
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
        model_config = dict(
            vocab_size=50257,
            block_size=128,
            n_layer=4,     # 4 Transformer blocks
            n_head=4,      # 4 Attention heads
            n_embd=256,    # 256 Embedding dimension
            dropout=0.1,
        )
        block_size = model_config["block_size"]
        learning_rate = 5e-4

    batch_size = 16    # Samples per gradient update
    epochs = 1
    data_fraction = "20%"  # Fraction of Alpaca to train on; raise toward "100%"
                           # for better quality if your hardware is fast enough

    # Load Data
    dataset, tokenizer = prepare_data(block_size=block_size, data_fraction=data_fraction)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    print(f"Dataset ready: {len(dataset):,} training windows, "
          f"{len(dataloader):,} batches/epoch")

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
    )
    model = GPT3Model(config).to(device)
    if resume_from_pretrained:
        model.load_state_dict(pretrained_ckpt["model"])

    # Optimizer (AdamW is standard for modern Transformers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    model.train()
    print("Starting training loop... (press Ctrl+C at any time to stop early and save progress)")

    save_path = "gpt3_trained_weights.pth"
    log_interval = 100
    window_start = time.time()
    try:
        for epoch in range(epochs):
            total_loss = 0.0
            for step, (x, y) in enumerate(dataloader):
                x, y = x.to(device), y.to(device)

                # Forward pass: Compute predictions and Cross-Entropy Loss
                logits, loss = model(x, targets=y)

                # Backward pass: Compute gradients and update model weights
                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                # Gradient clipping to prevent exploding gradients
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                optimizer.step()

                total_loss += loss.item()

                if step % log_interval == 0:
                    elapsed = time.time() - window_start
                    steps_per_sec = log_interval / elapsed if step > 0 else 1 / elapsed
                    window_start = time.time()
                    print(
                        f"Epoch {epoch+1} | Step {step}/{len(dataloader)} | "
                        f"Loss: {loss.item():.4f} | {steps_per_sec:.2f} steps/sec"
                    )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving current weights before exiting...")

    # -----------------------------------------------------------------------------
    # 3. Save Trained Weights
    # -----------------------------------------------------------------------------
    torch.save(model.state_dict(), save_path)
    print(f"Model weights saved to '{save_path}'")

if __name__ == "__main__":
    train()