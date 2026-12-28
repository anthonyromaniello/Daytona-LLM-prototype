import torch
from transformers import AutoTokenizer
from model import load_trained_model
from prompt_utils import format_prompt

tokenizer = AutoTokenizer.from_pretrained("gpt2")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_trained_model("gpt3_trained_weights.pth", device=device)

prompt = "How are you?"
ids = tokenizer.encode(format_prompt(prompt), return_tensors="pt").to(device)
generated_ids = []
for token in model.generate(ids, max_new_tokens=100, temperature=0.8, top_k=40):
    token_id = token.item()
    if token_id == tokenizer.eos_token_id:
        break
    generated_ids.append(token_id)
print(tokenizer.decode(generated_ids))