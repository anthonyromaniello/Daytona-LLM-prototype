import torch
from transformers import AutoTokenizer
from model import GPT3Model, GPT3Config
from prompt_utils import format_prompt

tokenizer = AutoTokenizer.from_pretrained("gpt2")
config = GPT3Config(block_size=128, n_layer=4, n_head=4, n_embd=256)
model = GPT3Model(config)
state = torch.load("gpt3_trained_weights.pth", map_location="cpu")
model.load_state_dict(state)
model.eval()

prompt = "How are you?"
ids = tokenizer.encode(format_prompt(prompt), return_tensors="pt")
generated_ids = []
for token in model.generate(ids, max_new_tokens=100, temperature=0.8, top_k=40):
    token_id = token.item()
    if token_id == tokenizer.eos_token_id:
        break
    generated_ids.append(token_id)
print(tokenizer.decode(generated_ids))