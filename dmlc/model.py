"""
Model definition: a large frozen embedding with a small trainable head.
"""

from typing import Dict, Optional

import torch
from torch import nn

from dmlc import config


class FrozenEmbeddingClassifier(nn.Module):
    """
    Embedding is intentionally large and frozen; only the head updates.
    """

    def __init__(self, vocab_size: int, embed_dim: int, num_classes: int, padding_idx: Optional[int] = None) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        # The cache experiment hinges on this tensor being big and immutable.
        self.embedding.weight.requires_grad_(False)
        self.head = nn.Linear(embed_dim, num_classes)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: [batch, seq_len] of int64 indices
        embedded = self.embedding(tokens)
        pooled = embedded.mean(dim=1)  # simple mean-pool across sequence
        logits = self.head(pooled)
        return logits


def build_model(meta: Dict, device: torch.device) -> FrozenEmbeddingClassifier:
    """
    Create a model using dataset metadata to keep shapes consistent.
    """
    vocab_size = int(meta.get("vocab_size", config.DEFAULT_VOCAB_SIZE))
    num_classes = int(meta.get("num_classes", config.DEFAULT_NUM_CLASSES))
    embed_dim = int(meta.get("embed_dim", config.DEFAULT_EMBED_DIM))
    model = FrozenEmbeddingClassifier(vocab_size=vocab_size, embed_dim=embed_dim, num_classes=num_classes)
    return model.to(device)


def save_head_checkpoint(path: str, model: FrozenEmbeddingClassifier, meta: Dict) -> None:
    """
    Persist only the small head parameters plus minimal metadata.
    """
    payload = {
        "head_state_dict": model.head.state_dict(),
        "vocab_size": meta.get("vocab_size"),
        "num_classes": meta.get("num_classes"),
        "embed_dim": getattr(model.embedding, "embedding_dim", None),
    }
    torch.save(payload, path)
