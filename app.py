import asyncio
import json
import torch
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from transformers import AutoTokenizer
from model import GPT3Model, GPT3Config
from prompt_utils import format_prompt

app = FastAPI(title="GPT Engine Interface")

# Initialize Tokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# 1. Instantiate the matching model configuration
config = GPT3Config(block_size=128, n_layer=4, n_head=4, n_embd=256)
model = GPT3Model(config)

# 2. Load the state dictionary saved from train.py
state_dict = torch.load("gpt3_trained_weights.pth", map_location="cpu")
model.load_state_dict(state_dict)

# 3. Set model to evaluation mode (disables dropout layers)
model.eval()

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

@app.post("/api/chat")
async def chat_stream(request: Request):
    data = await request.json()
    prompt = data.get("prompt", "")

    # Wrap the raw user input in the same instruction/response template the
    # model was trained on so it recognizes where to produce an answer.
    input_ids = tokenizer.encode(format_prompt(prompt), return_tensors="pt")

    async def event_generator():
        current_ids = input_ids.clone()
        # Generate tokens sequentially and stream back
        for token_tensor in model.generate(current_ids, max_new_tokens=100, temperature=0.7, top_k=40):
            token_id = token_tensor.item()
            # Stop once the model emits the end-of-text token, signalling it
            # considers its response complete.
            if token_id == tokenizer.eos_token_id:
                break
            token_str = tokenizer.decode([token_id])
            current_ids = torch.cat((current_ids, token_tensor), dim=1)
            
            yield f"data: {json.dumps({'token': token_str})}\n\n"
            await asyncio.sleep(0.02) # Yield control to async loop

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>AI Workspace Terminal</title>
        <script src="https://cdn.tailwindcss.com"></script>
    </head>
    <body class="bg-gray-900 text-gray-100 flex flex-col h-screen">
        <header class="border-b border-gray-800 p-4 font-bold text-lg flex items-center gap-2">
            <div class="w-3 h-3 rounded-full bg-green-500"></div>
            GPT-3 Model Interface
        </header>
        
        <main id="chat-box" class="flex-1 overflow-y-auto p-4 space-y-4 max-w-4xl w-full mx-auto">
            <div class="bg-gray-800 p-4 rounded-lg max-w-xl">
                Hello! I am your custom GPT model. Type a message below to start generating output.
            </div>
        </main>

        <footer class="p-4 border-t border-gray-800">
            <div class="max-w-4xl mx-auto flex gap-2">
                <input id="user-input" type="text" placeholder="Ask your model something..." 
                       class="flex-1 bg-gray-800 border border-gray-700 rounded-lg px-4 py-2 focus:outline-none focus:border-blue-500 text-white"
                       onkeydown="if(event.key === 'Enter') sendMessage()">
                <button onclick="sendMessage()" class="bg-blue-600 hover:bg-blue-700 px-6 py-2 rounded-lg font-medium transition">
                    Send
                </button>
            </div>
        </footer>

        <script>
            async function sendMessage() {
                const input = document.getElementById('user-input');
                const chatBox = document.getElementById('chat-box');
                const text = input.value.trim();
                if (!text) return;

                // Render User Prompt
                chatBox.innerHTML += `<div class="bg-blue-600/30 border border-blue-500/30 p-4 rounded-lg max-w-xl ml-auto">${text}</div>`;
                input.value = '';

                // Create AI Output Container
                const aiBubble = document.createElement('div');
                aiBubble.className = "bg-gray-800 p-4 rounded-lg max-w-xl";
                chatBox.appendChild(aiBubble);
                chatBox.scrollTop = chatBox.scrollHeight;

                // Stream response from server
                const response = await fetch('/api/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ prompt: text })
                });

                const reader = response.body.getReader();
                const decoder = new TextDecoder();

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;
                    
                    const chunk = decoder.decode(value);
                    const lines = chunk.split('\\n\\n');
                    for (const line of lines) {
                        if (line.startsWith('data: ')) {
                            const payload = JSON.parse(line.replace('data: ', ''));
                            aiBubble.innerText += payload.token;
                            chatBox.scrollTop = chatBox.scrollHeight;
                        }
                    }
                }
            }
        </script>
    </body>
    </html>
    """