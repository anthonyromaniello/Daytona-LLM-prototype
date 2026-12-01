"""
Stage 1: download a general-purpose pretraining corpus and tokenize it once
into flat binary files (train.bin / val.bin).

===============================================================================
WHY THIS SCRIPT EXISTS (read this if pretraining data pipelines are new to you)
===============================================================================
train.py's prepare_data() function is simple: it downloads a dataset, joins
every example into one giant Python string, tokenizes that whole string in
one call, and keeps the resulting list of token IDs sitting in RAM for the
entire training run. That's perfectly fine for Alpaca, which is only about
6 million tokens (small enough to comfortably fit in memory).

A real *pretraining* corpus (the kind used to teach a model general language
and facts, before any instruction-following is taught) is a different scale
entirely -- OpenWebText is roughly 9 BILLION tokens. You cannot hold that
many Python integers in RAM at once on an ordinary machine; even at a
best-case 2 bytes per token that's ~18GB just for the numbers, before
accounting for all the Python list/object overhead on top (which can easily
multiply that several times over).

The fix used here (and in most real-world GPT training code, including
Andrej Karpathy's nanoGPT, which this script's design is based on) is:
  1. Tokenize the ENTIRE corpus exactly once, right now, in this script.
  2. Write the resulting token IDs to a plain binary file on disk, back to
     back, with no extra Python object overhead -- just raw numbers.
  3. Later (in pretrain.py), instead of loading that file into RAM, we
     "memory-map" it: the operating system lets our program treat the file
     on disk as if it were an array in memory, loading only the small
     slices we actually touch. We only ever need a few thousand tokens in
     RAM at once (one training batch), no matter how many billions of
     tokens are sitting on disk.

This step itself is CPU + disk bound, NOT GPU bound -- it does not need your
GPU machine. Run it on any machine with enough disk space (see OUTPUT_DIR
below) and let it run unattended; it can take a few hours for the full
OpenWebText corpus (mostly spent downloading and tokenizing).

Usage:
    python prepare_pretraining_data.py
"""
import os

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm  # just a progress bar library -- purely cosmetic, no effect on the data


# -----------------------------------------------------------------------------
# Configuration -- edit these before running
# -----------------------------------------------------------------------------
DATASET_NAME = "Skylion007/openwebtext"  # ~24GB download, ~9B tokens once tokenized.
                                          # This is a reconstructed copy of the corpus
                                          # OpenAI used to train the original GPT-2.
OUTPUT_DIR = "pretrain_data"             # folder where train.bin / val.bin get written
VAL_FRACTION = 0.0005                    # ~0.05% of documents held out for validation.
                                          # We don't need much -- just enough that the
                                          # validation loss estimate (in pretrain.py)
                                          # isn't too noisy. Keeping it small maximizes
                                          # how much data is actually used for training.
NUM_PROC = max(1, (os.cpu_count() or 2) - 1)  # how many CPU processes to tokenize with
                                               # in parallel. Tokenizing ~9B tokens on a
                                               # single CPU core would take a very long
                                               # time, so Hugging Face's .map(num_proc=...)
                                               # splits the dataset into chunks and
                                               # tokenizes them on separate processes at
                                               # once. We leave one core free so your
                                               # machine doesn't become totally unresponsive.
SHARD_SIZE = 1024                        # how many documents we tokenize-and-write to
                                          # disk at a time, inside write_split_to_bin().
                                          # This is purely about controlling *our own*
                                          # memory usage while writing -- see that
                                          # function's docstring for why it matters.


def tokenize_example(example, tokenizer, eos_id):
    """Encode one document's raw text into a list of GPT-2 token IDs.

    We append the tokenizer's end-of-text token ID after every document.
    Without this, if two unrelated documents end up next to each other in
    the token stream (which they will, since we concatenate everything into
    one long sequence), the model would have no signal that one document
    ended and a new, unrelated one began -- it would just see a confusing
    run-on blob of text. The end-of-text token acts like a clear "THE END"
    marker the model can learn to recognize. This is the exact same trick
    train.py already uses between Alpaca instruction/response examples.

    HF `datasets`' .map() calls this function once per example (a dict with
    a "text" key, since that's the dataset's column name) and expects a dict
    of new columns back -- here, "ids" (the token list) and "len" (its
    length, which we precompute so write_split_to_bin() doesn't have to
    re-measure it later).
    """
    ids = tokenizer.encode(example["text"])
    ids.append(eos_id)
    return {"ids": ids, "len": len(ids)}


def write_split_to_bin(dset, filename):
    """Write a tokenized Hugging Face Dataset's "ids" column to a flat
    uint16 binary file on disk, in shards -- i.e. a small batch of documents
    at a time -- so we never need to hold the *entire* tokenized split (which
    could be billions of numbers) in memory all at once.

    Why uint16 specifically? Every GPT-2 token ID is a number between 0 and
    50256 (the vocab size is 50257). uint16 can store any value from 0 to
    65535, which comfortably covers that range while using only 2 bytes per
    token. The far more common default, int64, uses 8 bytes per token --
    4x more disk space for no benefit here, since we'd never actually use
    numbers that large.

    How the writing works, step by step:
      1. First we add up the "len" column across every document to figure
         out the *total* number of tokens in this split. We need this
         upfront because np.memmap requires you to declare the full output
         file size before writing to it (mode="w+" creates/allocates the
         file to exactly that size on disk right away).
      2. We create the memmap -- think of `arr` as a numpy array that is
         secretly backed by a file on disk instead of RAM. Writing to a
         slice of `arr` writes directly to that position in the file.
      3. We loop through the dataset in chunks of SHARD_SIZE documents at a
         time (not one document at a time, which would be slow due to
         per-call overhead, and not all documents at once, which would
         defeat the whole point of using a memmap). For each chunk, we
         concatenate that chunk's token lists into one small numpy array
         and copy it into the correct slice of `arr`.
      4. `idx` tracks our current writing position in the output file,
         advancing by however many tokens we just wrote.
    """
    total_tokens = int(np.sum(dset["len"], dtype=np.uint64))
    print(f"Writing {total_tokens:,} tokens to {filename} ...")

    arr = np.memmap(filename, dtype=np.uint16, mode="w+", shape=(total_tokens,))

    idx = 0
    for start in tqdm(range(0, len(dset), SHARD_SIZE), desc=f"writing {os.path.basename(filename)}"):
        # dset[start:start+SHARD_SIZE] is a "batched" access into the HF
        # Dataset -- it returns a dict like {"ids": [[...], [...], ...], ...}
        # rather than a list of individual examples, which is faster.
        shard = dset[start : start + SHARD_SIZE]
        shard_ids = np.concatenate([np.array(doc_ids, dtype=np.uint16) for doc_ids in shard["ids"]])
        arr[idx : idx + len(shard_ids)] = shard_ids
        idx += len(shard_ids)

    # memmap writes can be buffered by the OS; flush() forces everything
    # actually onto disk before we move on (e.g. before reporting file size).
    arr.flush()
    print(f"Done: {filename} ({os.path.getsize(filename) / 1e9:.2f} GB on disk)")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # use the same GPT-2 BPE tokenizer as the rest of this repo (train.py,
    # app.py, textGenTest.py all load "gpt2" too) so that every stage of the
    # pipeline agrees on what each token ID means.
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    eos_id = tokenizer.eos_token_id

    print(f"Loading {DATASET_NAME} (first run downloads the full dataset -- "
          f"for OpenWebText that's ~24GB, budget time + disk space) ...")
    # load_dataset downloads (and caches locally, so re-running this script
    # won't re-download) the dataset and returns a Hugging Face Dataset
    # object -- think of it like a big, disk-backed table with one row per
    # document and (for this dataset) one column, "text".
    dataset = load_dataset(DATASET_NAME, split="train", num_proc=NUM_PROC)

    print("Splitting off a small validation set...")
    # train_test_split is scikit-learn-style: it randomly shuffles (using a
    # fixed `seed` so the split is reproducible if you ever re-run this) and
    # carves off VAL_FRACTION of the rows into a separate "test" split, which
    # we immediately rename to "val" (validation) since that's the more
    # conventional name for "held-out data used to check training progress"
    # as opposed to "test" (held-out data used only for a final evaluation).
    split_dataset = dataset.train_test_split(test_size=VAL_FRACTION, seed=2357, shuffle=True)
    split_dataset["val"] = split_dataset.pop("test")

    print("Tokenizing (CPU-bound; uses all your cores via num_proc)...")
    # .map() runs tokenize_example() over every single document. Passing
    # num_proc=NUM_PROC tells Hugging Face to split the dataset into that
    # many chunks and tokenize them simultaneously in separate processes --
    # on a multi-core machine this can be many times faster than a single
    # process working through billions of tokens alone.
    # remove_columns=["text"] drops the original raw text column once we
    # have "ids"/"len", since we don't need the text anymore and dropping it
    # keeps the dataset (and its on-disk cache) smaller.
    tokenized = split_dataset.map(
        lambda example: tokenize_example(example, tokenizer, eos_id),
        remove_columns=["text"],
        desc="tokenizing",
        num_proc=NUM_PROC,
    )

    # tokenized is a dict-like object with one entry per split, e.g.
    # {"train": <Dataset>, "val": <Dataset>}. We write each one to its own
    # .bin file.
    for split, dset in tokenized.items():
        write_split_to_bin(dset, os.path.join(OUTPUT_DIR, f"{split}.bin"))

    print("\nAll done. You should now have:")
    for split in tokenized:
        print(f"  {os.path.join(OUTPUT_DIR, split + '.bin')}")
    print("\nCopy (or move) the pretrain_data/ folder over to your GPU machine, "
          "then run pretrain.py there.")


if __name__ == "__main__":
    main()
