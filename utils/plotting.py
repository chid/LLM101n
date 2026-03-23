"""Shared plotting utilities for LLM101n course."""

import matplotlib.pyplot as plt


def plot_losses(train_losses, val_losses=None, title="Training Loss"):
    """Plot training (and optionally validation) loss curves."""
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train")
    if val_losses is not None:
        plt.plot(val_losses, label="Validation")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_distribution(values, title="Distribution", xlabel="Value", bins=50):
    """Plot a histogram of values."""
    plt.figure(figsize=(10, 5))
    plt.hist(values, bins=bins, edgecolor="black", alpha=0.7)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_attention_weights(weights, tokens=None, title="Attention Weights"):
    """Visualize attention weight matrix as a heatmap."""
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(weights, cmap="Blues")
    if tokens is not None:
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=90)
        ax.set_yticklabels(tokens)
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.show()


def plot_embeddings_2d(embeddings, labels=None, title="2D Embeddings"):
    """Plot 2D embeddings (e.g., after PCA/t-SNE)."""
    plt.figure(figsize=(10, 8))
    plt.scatter(embeddings[:, 0], embeddings[:, 1], alpha=0.6, s=20)
    if labels is not None:
        for i, label in enumerate(labels):
            plt.annotate(label, (embeddings[i, 0], embeddings[i, 1]),
                         fontsize=7, alpha=0.7)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.show()
