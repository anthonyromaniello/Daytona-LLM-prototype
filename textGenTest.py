"""Quick CLI generation check without the web server.

    python textGenTest.py                      # newest checkpoint in models/
    python textGenTest.py models/<name>.pth    # a specific checkpoint
"""
import glob
import os
import sys

import torch
from transformers import AutoTokenizer
from checkpoints import MODELS_DIR
from model import load_trained_model
from prompt_utils import format_prompt

if len(sys.argv) > 1:
    path = sys.argv[1]
else:
    candidates = glob.glob(os.path.join(MODELS_DIR, "*.pth"))
    if not candidates:
        sys.exit(f"No checkpoints in {MODELS_DIR}/ -- run train.py first.")
    path = max(candidates, key=os.path.getmtime)
print(f"Using {path}")

tokenizer = AutoTokenizer.from_pretrained("gpt2")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_trained_model(path, device=device)

prompt = "How are you?"
ids = tokenizer.encode(format_prompt(prompt), return_tensors="pt").to(device)
generated_ids = []
for token in model.generate(ids, max_new_tokens=100, temperature=0.8, top_k=40):
    token_id = token.item()
    if token_id == tokenizer.eos_token_id:
        break
    generated_ids.append(token_id)
print(tokenizer.decode(generated_ids))
