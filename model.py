import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

class GPT3Config:
    """Configurable model parameters. 
    Adjust layers/embed_dim when local CPU testing vs distributed GPU training.
    """
    def __init__(
        self,
        vocab_size: int = 50257,  # Standard BPE Vocab
        block_size: int = 1024,   # Context window
        n_layer: int = 12,        # Number of transformer blocks (Scale up for larger models)
        n_head: int = 12,         # Number of attention heads
        n_embd: int = 768,        # Embedding dimension
        dropout: float = 0.1,
        # Gradient checkpointing: instead of keeping every transformer block's
        # intermediate activations in memory for the backward pass, keep only
        # each block's *input* and recompute the rest during backward. Costs
        # roughly 30% more compute per step, but cuts activation memory by a
        # large factor -- on an 8GB GPU that is the difference between a
        # micro-batch of 1-2 and a micro-batch of 8+ for a ~250M model.
        # This is a training-time setting only; it does not change the
        # weights, so checkpoints load fine with it on or off.
        gradient_checkpointing: bool = False,
    ):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.dropout = dropout
        self.gradient_checkpointing = gradient_checkpointing


# Named model sizes. Parameter counts include the (tied) 50257x n_embd token
# embedding, which is ~38M of the total at n_embd=768 and ~51M at 1024.
MODEL_PRESETS = {
    # Original CPU-trained model (~16M params). Still what app.py falls back
    # to for old weight files that were saved without a config.
    "tiny": dict(block_size=128, n_layer=4, n_head=4, n_embd=256),
    # GPT-2 small (~124M params).
    "gpt2-small": dict(block_size=1024, n_layer=12, n_head=12, n_embd=768),
    # Sized for an 8GB RTX 3070 (~253M params). Weights + grads + AdamW state
    # take ~16 bytes/param (~4GB), leaving ~3GB for activations -- which only
    # fits a useful micro-batch with gradient checkpointing enabled.
    "rtx3070": dict(block_size=1024, n_layer=16, n_head=16, n_embd=1024),
}

class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPT3Config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # Key, Query, Value projections for all heads
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

        # Causal mask to ensure attention is only applied to the left in the input sequence
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(
                1, 1, config.block_size, config.block_size
            )
        )

    def forward(self, x):
        B, T, C = x.size() # Batch size, sequence length, embedding dimensionality

        # Calculate query, key, values for all heads in batch and move head dim to front
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # Causal self-attention. scaled_dot_product_attention computes the
        # same softmax(QK^T/sqrt(d) + causal mask)V as the explicit version,
        # but dispatches to a fused FlashAttention / memory-efficient kernel
        # on CUDA that never materializes the (B, nh, T, T) attention matrix
        # -- at T=1024 that matrix alone would be hundreds of MB per
        # micro-batch. (The `bias` mask buffer above is unused now but kept
        # so existing checkpoints, which contain it, still load.)
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        ) # (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # Re-assemble head outputs side-by-side

        return self.c_proj(y)

class Block(nn.Module):
    """ Transformer block combining LayerNorm, Attention, and Feed-Forward Network """
    def __init__(self, config: GPT3Config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(approximate='tanh'),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class GPT3Model(nn.Module):
    def __init__(self, config: GPT3Config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight sharing scheme
        self.transformer.wte.weight = self.lm_head.weight

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is {self.config.block_size}"

        pos = torch.arange(0, t, dtype=torch.long, device=device)

        # Forward the GPT model
        tok_emb = self.transformer.wte(idx) # Token embeddings of shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos) # Position embeddings of shape (t, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)

        use_ckpt = (self.config.gradient_checkpointing and self.training
                    and torch.is_grad_enabled())
        for block in self.transformer.h:
            if use_ckpt:
                # use_reentrant=False is the recommended implementation; RNG
                # state is preserved so dropout masks match on recompute.
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
            return logits, loss
        else:
            logits = self.lm_head(x[:, [-1], :]) # Focus on last position
            return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            yield idx_next


def load_checkpoint(path: str, **kwargs):
    """torch.load with memory-mapping, so tensors are only read from disk when
    used (pretrain.py checkpoints also hold optimizer state, ~2x the weights,
    that inference never touches). Falls back to a normal load for files in
    the pre-zipfile format, which can't be memory-mapped."""
    try:
        return torch.load(path, map_location="cpu", mmap=True, **kwargs)
    except RuntimeError as e:
        if "mmap" not in str(e):
            raise
        return torch.load(path, map_location="cpu", **kwargs)


def load_trained_model(path: str, device: str = "cpu") -> GPT3Model:
    """Load weights saved by train.py for inference (app.py, textGenTest.py).

    Current checkpoints are {"model": state_dict, "config": {...}}, so the
    architecture is rebuilt to match whatever size was trained. Older files
    were a bare state_dict of the "tiny" model, which is assumed as fallback.
    """
    ckpt = load_checkpoint(path)
    if isinstance(ckpt, dict) and "model" in ckpt and "config" in ckpt:
        cfg = dict(ckpt["config"])
        state_dict = ckpt["model"]
    else:
        cfg = dict(MODEL_PRESETS["tiny"])
        state_dict = ckpt
    cfg["gradient_checkpointing"] = False  # inference only
    model = GPT3Model(GPT3Config(**cfg))
    model.load_state_dict(state_dict)
    return model.to(device).eval()
