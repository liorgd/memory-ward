"""The doctor.

Ward analogy:
    The doctor walks in cold every shift (LLM inference is stateless),
    reads only the pages the nurse hands over (the retrieved memories),
    and answers the question in front of them. The doctor never browses
    the whole chart -- that is the entire premise of the architecture.

Two interchangeable doctors:

    StubDoctor   -- a deterministic resident for local dev and tests.
                    Quotes the retrieved pages verbatim. Zero downloads.
    OllamaDoctor -- a real LLM served by a local Ollama daemon (used in CI,
                    where the model can be pulled).

Swapping doctors changes one constructor argument and nothing else --
the memory system neither knows nor cares who is on shift.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Protocol

SYSTEM_PROMPT = (
    "You are an assistant answering strictly from the MEMORIES provided. "
    "If the memories are insufficient, say you don't know. "
    "Prefer the most recent memory when memories conflict. Be concise."
)


class Doctor(Protocol):
    def answer(self, question: str, memories: list[str]) -> str: ...


class StubDoctor:
    """Deterministic resident: no model, no network, referee-friendly."""

    def answer(self, question: str, memories: list[str]) -> str:
        if not memories:
            return "I don't know -- no relevant memories were retrieved."
        lines = "; ".join(memories)
        return f"Based on retrieved memory: {lines}"


class OllamaDoctor:
    """A real LLM behind the same interface."""

    def __init__(self, model: str = "llama3.2:1b",
                 base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url

    def answer(self, question: str, memories: list[str]) -> str:
        memory_block = "\n".join(f"- {m}" for m in memories) or "(none)"
        prompt = f"MEMORIES:\n{memory_block}\n\nQUESTION: {question}\n\nANSWER:"
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(
                {
                    "model": self.model,
                    "system": SYSTEM_PROMPT,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.0},
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read())["response"].strip()
