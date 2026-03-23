"""Shared data loading utilities for LLM101n course."""

import os
import random

def load_tiny_stories_sample(num_stories=1000, seed=42):
    """Load a sample from the TinyStories dataset.

    Attempts to load from HuggingFace datasets library.
    Falls back to a small built-in sample for offline use.
    """
    try:
        from datasets import load_dataset
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        stories = []
        for i, example in enumerate(ds):
            if i >= num_stories:
                break
            stories.append(example["text"])
        return stories
    except Exception:
        return _builtin_sample()


def _builtin_sample():
    """Minimal built-in stories for offline/testing use."""
    return [
        "Once upon a time, there was a little girl named Lily. She loved to play in the park with her friends. One day, she found a big red ball.",
        "Tom had a small dog named Max. Max liked to run and jump. They played together every day after school.",
        "There was a bird that lived in a tall tree. The bird could sing beautiful songs. All the animals loved to listen.",
        "Sara went to the store with her mom. She wanted to buy a new toy. Her mom said she could pick one thing.",
        "A little boy found a shiny rock by the river. He put it in his pocket. He showed it to all his friends at school.",
    ]


def create_vocab(texts):
    """Create a character-level vocabulary from a list of texts."""
    chars = sorted(set("".join(texts)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def encode(text, stoi):
    """Encode a string to a list of integers."""
    return [stoi[ch] for ch in text]


def decode(indices, itos):
    """Decode a list of integers to a string."""
    return "".join(itos[i] for i in indices)


def train_val_split(data, val_fraction=0.1, seed=42):
    """Split data into train and validation sets."""
    random.seed(seed)
    indices = list(range(len(data)))
    random.shuffle(indices)
    split = int(len(data) * (1 - val_fraction))
    train_idx = indices[:split]
    val_idx = indices[split:]
    if isinstance(data, list):
        return [data[i] for i in train_idx], [data[i] for i in val_idx]
    else:
        return data[train_idx], data[val_idx]
