"""Shared Alpaca-style instruction/response prompt formatting.

train.py trains on tatsu-lab/alpaca, whose `text` field already contains the
full "### Instruction:\n...\n\n### Response:\n..." template. At inference
time (app.py, textGenTest.py) we need to wrap raw user input in that same
template so the model recognizes the pattern it was trained on.
"""

ALPACA_PROMPT_NO_INPUT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)


def format_prompt(instruction: str) -> str:
    """Wrap a raw user instruction in the Alpaca "no input" prompt template."""
    return ALPACA_PROMPT_NO_INPUT.format(instruction=instruction.strip())
