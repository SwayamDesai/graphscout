"""Local embeddings via sentence-transformers (bge-small). Free at any corpus size.

Device auto-detects MPS (Apple Silicon) -> CUDA -> CPU with graceful fallback, so the
same code runs on a laptop and in CI. The model is loaded lazily and pinned by name
(ADR-003); changing it invalidates the whole index, so re-embedding is a deliberate step.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cached_property

import numpy as np


def _pick_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# BGE v1.5 retrieval is asymmetric: passages are embedded as-is, but short queries
# benefit from an instruction prefix. Passages carry our own title/section context.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        batch_size: int = 64,
        query_instruction: str = BGE_QUERY_INSTRUCTION,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.query_instruction = query_instruction
        self._device = device or _pick_device()

    @cached_property
    def _model(self) -> object:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.model_name, device=self._device)

    @property
    def token_counter(self) -> Callable[[str], int]:
        """The model's own tokenizer length — the exact counter to hand the chunker."""
        tokenizer = self._model.tokenizer  # type: ignore[attr-defined]

        def count(text: str) -> int:
            # verbose=False suppresses the ">512 token" length warning; it's just a
            # size probe for the chunker, which then splits anything oversized.
            return len(tokenizer.encode(text, add_special_tokens=False, verbose=False))

        return count

    def encode(self, texts: list[str], *, normalize: bool = True) -> np.ndarray:
        """Return an (n, dim) float32 array. Normalized vectors -> cosine == inner product."""
        vecs = self._model.encode(  # type: ignore[attr-defined]
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=len(texts) > 1000,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_query(self, query: str, *, normalize: bool = True) -> np.ndarray:
        """Embed a single search query with the BGE instruction prefix. Returns (dim,)."""
        vecs = self.encode([self.query_instruction + query], normalize=normalize)
        return np.asarray(vecs[0], dtype=np.float32)
