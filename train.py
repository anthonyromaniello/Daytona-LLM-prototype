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

def prepare_data(block_size=128):
    print("Loading raw dataset from Hugging Face...")
    # Load TinyStories (small, fast, ideal for teaching tiny GPT models English)
    dataset = load_dataset("roneneldan/TinyStories", split="train[:1%]") # Use 1% for quick local demo

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    print("Tokenizing raw text...")
    # Combine all text samples into a single stream of text
    full_text = " ".join(dataset["text"])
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
    block_size = 128   # Sequence length per input sample
    batch_size = 16    # Samples per gradient update
    learning_rate = 5e-4
    epochs = 1

    # Load Data
    dataset, tokenizer = prepare_data(block_size=block_size)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Initialize Model Architecture (Small configuration for fast training)
    config = GPT3Config(
        vocab_size=50257,
        block_size=block_size,
        n_layer=4,     # 4 Transformer blocks
        n_head=4,      # 4 Attention heads
        n_embd=256,    # 256 Embedding dimension
        dropout=0.1
    )
    model = GPT3Model(config).to(device)

    # Optimizer (AdamW is standard for modern Transformers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    model.train()
    print("Starting training loop...")
    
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

            if step % 100 == 0:
                print(f"Epoch {epoch+1} | Step {step}/{len(dataloader)} | Loss: {loss.item():.4f}")

    # -----------------------------------------------------------------------------
    # 3. Save Trained Weights
    # -----------------------------------------------------------------------------
    save_path = "gpt3_trained_weights.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Training complete! Model weights saved to '{save_path}'")

if __name__ == "__main__":
    train()