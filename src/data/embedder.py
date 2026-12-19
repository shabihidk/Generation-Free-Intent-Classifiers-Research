"""Local deterministic sentence embedding helper using all-MiniLM-L6-v2.

Implements the exact official `sentence-transformers/all-MiniLM-L6-v2` pipeline
(Transformer max_length=256 -> attention-masked mean pooling -> L2 normalization)
directly on top of `transformers` + `torch` so it runs cleanly offline inside
restricted environments with zero extra dependencies beyond `requirements.txt`.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class MiniLMEmbedder:
    """Deterministic L2-normalized sentence embedder for all-MiniLM-L6-v2."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBED_MODEL,
        device: str | None = None,
        max_length: int = 256,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Prefer local cache first so sandboxed/offline runs never stall on DNS retries.
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self.model = AutoModel.from_pretrained(model_name, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def encode(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        """Return float32 L2-normalized embeddings of shape (len(texts), dim)."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        chunks: list[np.ndarray] = []
        n = len(texts)
        for start in range(0, n, batch_size):
            batch_texts = list(texts[start : start + batch_size])
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            outputs = self.model(**encoded)
            token_embeddings = outputs.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
            pooled = torch.sum(token_embeddings * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            normalized = F.normalize(pooled, p=2, dim=1)
            chunks.append(normalized.cpu().numpy().astype(np.float32))

        return np.vstack(chunks)
