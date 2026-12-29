"""Offline stand-in tokenizer for dummy checkpoints (scripts/make_dummy_models.py).

Trained checkpoints need the real GPT-2 tokenizer: they were trained on its
vocabulary, so its token ids are what they understand. It is downloaded from
Hugging Face on first use and cached. Dummy checkpoints have random weights
and produce random token ids whatever the input, so for them the real
vocabulary adds nothing -- and requiring a download would stop UI/API
development on machines without Hugging Face access.

This tokenizer implements the small part of the Hugging Face tokenizer
interface app.py uses (`encode`, `decode`, `eos_token_id`):
  - encode: splits text roughly the way GPT-2 does (words with their leading
    space, punctuation, whitespace runs) and hashes each piece to an id, so
    token counts -- shown in the UI against the context window -- are close
    to what a real model would see (~4 characters per token);
  - decode: maps every id to a word from a fixed list, with occasional
    punctuation and paragraph breaks, so streamed gibberish looks like text.
Ids are below 50,000, so this assumes a GPT-2-sized vocabulary, as used by
scripts/make_dummy_models.py.
"""
import re
import zlib

import torch

# GPT-2's end-of-text id, so dummy models stop the same way trained ones do
# whenever they happen to generate it.
EOS_TOKEN_ID = 50256

_WORDS = (
    "the model streams tokens one at a time while random weights produce words "
    "that only look like language because this checkpoint was never trained so "
    "every reply is noise shaped into sentences for testing the interface with "
    "loading switching stopping and regenerating replies across several models "
    "attention layer context window prompt response gradient embedding vector"
).split()


# Approximates GPT-2's pre-tokenization: optional space + word, optional
# space + run of punctuation, or whitespace.
_PIECES = re.compile(r" ?\w+| ?[^\w\s]+|\s+")
_ID_SPACE = 50000


class DevTokenizer:
    eos_token_id = EOS_TOKEN_ID

    def encode(self, text: str, return_tensors: str | None = None):
        ids = [zlib.crc32(piece.encode("utf-8")) % _ID_SPACE for piece in _PIECES.findall(text)]
        return torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids

    def decode(self, ids) -> str:
        parts = []
        for i in ids:
            i = int(i)
            if i == EOS_TOKEN_ID:
                continue
            word = _WORDS[i % len(_WORDS)]
            if i % 97 == 0:
                parts.append(word + ".\n\n")
            elif i % 13 == 0:
                parts.append(word + ". ")
            elif i % 11 == 0:
                parts.append(word + ", ")
            else:
                parts.append(word + " ")
        return "".join(parts)
