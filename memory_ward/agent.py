"""The ward protocol.

Ward analogy:
    This is the standing procedure that fires on every question, in order:

        triage    -- the clerk turns the question into a rack lookup key
        retrieve  -- the nurse applies the silent four-signal weighing
        reason    -- the doctor answers from the handed-over pages only
        memorize  -- the exchange itself becomes a new chart page

    No step knows the internals of the others; the protocol only routes.

Implementation:
    A LangGraph StateGraph with four nodes. The state dict is the folder
    that physically moves from station to station.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .doctor import Doctor
from .embedder import Embedder
from .policy import RetrievalPolicy, ScoredMemory
from .store import MemoryStore


class WardState(TypedDict, total=False):
    question: str
    now: float  # simulated clock, injected by the caller
    query_embedding: list[float]
    retrieved: list[ScoredMemory]
    answer: str
    remember_exchange: bool


class MemoryAgent:
    def __init__(
        self,
        store: MemoryStore,
        embedder: Embedder,
        policy: RetrievalPolicy,
        doctor: Doctor,
        top_k: int = 3,
    ):
        self.store = store
        self.embedder = embedder
        self.policy = policy
        self.doctor = doctor
        self.top_k = top_k
        self.graph = self._build()

    # ------------------------------------------------------------------ nodes
    def _triage(self, state: WardState) -> WardState:
        return {"query_embedding": self.embedder.embed(state["question"])}

    def _retrieve(self, state: WardState) -> WardState:
        retrieved = self.policy.retrieve(
            state["query_embedding"], now=state["now"], k=self.top_k
        )
        return {"retrieved": retrieved}

    def _reason(self, state: WardState) -> WardState:
        memories = [s.memory.text for s in state["retrieved"]]
        return {"answer": self.doctor.answer(state["question"], memories)}

    def _memorize(self, state: WardState) -> WardState:
        if state.get("remember_exchange"):
            note = f"Q: {state['question']} A: {state['answer']}"
            self.store.add(
                note,
                self.embedder.embed(note),
                now=state["now"],
                importance=0.3,  # routine exchanges are low-importance by default
            )
        return {}

    # ------------------------------------------------------------------ graph
    def _build(self):
        g = StateGraph(WardState)
        g.add_node("triage", self._triage)
        g.add_node("retrieve", self._retrieve)
        g.add_node("reason", self._reason)
        g.add_node("memorize", self._memorize)
        g.add_edge(START, "triage")
        g.add_edge("triage", "retrieve")
        g.add_edge("retrieve", "reason")
        g.add_edge("reason", "memorize")
        g.add_edge("memorize", END)
        return g.compile()

    # ------------------------------------------------------------------ public
    def ingest(self, text: str, now: float, importance: float = 0.5) -> int:
        """Write a fact straight into the chart (outside the Q&A loop)."""
        return self.store.add(text, self.embedder.embed(text), now, importance)

    def ask(self, question: str, now: float,
            remember_exchange: bool = False) -> WardState:
        return self.graph.invoke(
            {
                "question": question,
                "now": now,
                "remember_exchange": remember_exchange,
            }
        )
