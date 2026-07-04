"""The retrieval policy and the night-shift consolidation.

This module is the heart of the project. Everything else is plumbing.

Ward analogy:
    When a doctor asks the rack a question, the *best* pages are not simply
    the ones most about the topic. A senior nurse silently weighs four
    things before handing pages over:

        relevance  -- is this page about what the doctor asked?
        recency    -- notes from this morning beat notes from last month
        frequency  -- pages the whole team keeps consulting matter more
        importance -- an allergy line outranks a lunch-menu line, always

    The doctor never sees this weighing. They just receive the right pages.
    That invisibility is the design goal: the rules are *activated silently*
    on every query, while the chart keeps thickening underneath.

    At night, a registrar walks the ward and curates: stale, unimportant,
    never-consulted pages are moved to the basement archive (not shredded --
    archived), keeping the rack fast and the signal clean.

The scoring follows the retrieval function of Stanford's Generative Agents
(Park et al., 2023): a weighted sum of normalized relevance, recency and
importance -- extended here with a frequency term, per MemGPT/Letta-style
tiering.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .store import Memory, MemoryStore

SECONDS_PER_DAY = 86400.0


@dataclass
class PolicyWeights:
    """How much the nurse cares about each signal. Sum is normalized away."""

    relevance: float = 1.0
    recency: float = 0.7
    importance: float = 0.6
    frequency: float = 0.3
    recency_half_life_days: float = 7.0  # a memory loses half its freshness weekly


@dataclass
class ScoredMemory:
    memory: Memory
    similarity: float
    recency: float
    frequency: float
    score: float
    breakdown: dict = field(default_factory=dict)


class RetrievalPolicy:
    """Stage two: 'rerank narrow'. Re-scores the rack's wide candidate set."""

    def __init__(self, store: MemoryStore, weights: PolicyWeights | None = None):
        self.store = store
        self.w = weights or PolicyWeights()

    # ---------------------------------------------------------------- signals
    def _recency(self, mem: Memory, now: float) -> float:
        """Exponential decay: 1.0 when written just now, 0.5 after one
        half-life, 0.25 after two... Never quite zero -- old truths fade,
        they don't vanish."""
        age_days = max(0.0, (now - mem.created_at) / SECONDS_PER_DAY)
        return 0.5 ** (age_days / self.w.recency_half_life_days)

    def _frequency(self, mem: Memory, max_access: int) -> float:
        """Log-scaled and normalized against the busiest page on the ward,
        so one obsessively re-read page can't drown everything else."""
        if max_access <= 0:
            return 0.0
        return math.log1p(mem.access_count) / math.log1p(max_access)

    # --------------------------------------------------------------- retrieve
    def retrieve(
        self,
        query_embedding: list[float],
        now: float,
        k: int = 3,
        wide_k: int = 20,
    ) -> list[ScoredMemory]:
        """The full two-stage pattern.

        Stage 1 (the rack):   similarity search, retrieve wide (wide_k).
        Stage 2 (the nurse):  weighted re-score, hand over narrow (k).

        Side effect: the pages actually handed over get their access stamp
        updated -- consultation today *is* tomorrow's frequency signal.
        """
        candidates = self.store.similarity_search(query_embedding, k=wide_k)
        if not candidates:
            return []

        max_access = max(m.access_count for m, _ in candidates)
        w = self.w
        total_w = w.relevance + w.recency + w.importance + w.frequency

        scored: list[ScoredMemory] = []
        for mem, sim in candidates:
            rec = self._recency(mem, now)
            freq = self._frequency(mem, max_access)
            score = (
                w.relevance * sim
                + w.recency * rec
                + w.importance * mem.importance
                + w.frequency * freq
            ) / total_w
            scored.append(
                ScoredMemory(
                    memory=mem,
                    similarity=sim,
                    recency=rec,
                    frequency=freq,
                    score=score,
                    breakdown={
                        "similarity": round(sim, 3),
                        "recency": round(rec, 3),
                        "importance": round(mem.importance, 3),
                        "frequency": round(freq, 3),
                    },
                )
            )

        scored.sort(key=lambda s: s.score, reverse=True)
        top = scored[:k]
        for s in top:  # consultation feeds the frequency signal
            self.store.touch(s.memory.id, now)
        return top


class Consolidator:
    """The night-shift registrar: curates the chart so the rack stays sharp.

    Archives memories that are simultaneously stale (older than
    `stale_after_days`), unimportant (below `importance_floor`) and
    unconsulted (accessed fewer than `min_access` times). All three must
    hold -- an old, never-read allergy note still stays active, because
    importance protects it.
    """

    def __init__(
        self,
        store: MemoryStore,
        stale_after_days: float = 14.0,
        importance_floor: float = 0.4,
        min_access: int = 1,
    ):
        self.store = store
        self.stale_after_days = stale_after_days
        self.importance_floor = importance_floor
        self.min_access = min_access

    def run(self, now: float) -> list[Memory]:
        """One pass of the night shift. Returns what was archived."""
        archived = []
        for mem in self.store.all_active():
            age_days = (now - mem.created_at) / SECONDS_PER_DAY
            stale = age_days > self.stale_after_days
            unimportant = mem.importance < self.importance_floor
            unconsulted = mem.access_count < self.min_access
            if stale and unimportant and unconsulted:
                self.store.set_status(mem.id, "archived")
                archived.append(mem)
        return archived
