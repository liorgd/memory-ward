"""The triage clerk.

Ward analogy:
    The clerk doesn't treat anyone. Their whole job is filing: reading each
    new chart page and deciding *where in the rack* it belongs, so that a
    doctor's question later lands on the right pages.

Implementation:
    A single interface with two interchangeable clerks:

    HashingEmbedder -- a lexical clerk (scikit-learn HashingVectorizer).
        No model download, fixed dimensions, runs anywhere. Files pages by
        the words they contain. Used for local dev and fast tests.

    OllamaEmbedder -- a semantic clerk (nomic-embed-text via Ollama).
        Files pages by *meaning*. Used in CI, where models can be pulled.

    The rest of the system never knows which clerk is on shift -- that is
    the point of the interface.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Protocol

from sklearn.feature_extraction.text import HashingVectorizer


class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Lexical clerk: deterministic, dependency-light, zero downloads."""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self._vec = HashingVectorizer(
            n_features=dim, norm="l2", alternate_sign=False, stop_words="english"
        )

    def embed(self, text: str) -> list[float]:
        return self._vec.transform([text]).toarray()[0].tolist()


class OllamaEmbedder:
    """Semantic clerk: real embedding model served by a local Ollama daemon."""

    def __init__(self, model: str = "nomic-embed-text", dim: int = 768,
                 base_url: str = "http://localhost:11434"):
        self.model = model
        self.dim = dim
        self.base_url = base_url

    def embed(self, text: str) -> list[float]:
        req = urllib.request.Request(
            f"{self.base_url}/api/embeddings",
            data=json.dumps({"model": self.model, "prompt": text}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read())["embedding"]
