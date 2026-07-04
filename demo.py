"""memory-ward demo: a 30-day simulated timeline.

What this demonstrates, in one run:

1. ACCUMULATION -- facts keep flowing in; nothing is ever deleted mid-run.
2. SILENT TIERING -- the same question asked on day 2 and day 30 returns
   different memories, because recency/frequency/importance re-weigh the
   candidates invisibly. The caller only ever says `ask(...)`.
3. IMPORTANCE AS ARMOR -- an old but critical fact (the allergy) keeps
   surfacing while old trivia sinks.
4. CONSOLIDATION -- the night-shift pass archives stale, unimportant,
   never-consulted memories; the chart thins without losing anything
   critical.

Run modes:
    python demo.py           -> stub doctor + hashing embedder (no downloads)
    python demo.py --ollama  -> real LLM + real embeddings via local Ollama
"""

from __future__ import annotations

import argparse
import sys

from memory_ward import (
    Consolidator,
    HashingEmbedder,
    MemoryAgent,
    MemoryStore,
    OllamaDoctor,
    OllamaEmbedder,
    RetrievalPolicy,
    StubDoctor,
)

DAY = 86400.0
T0 = 1_750_000_000.0  # arbitrary epoch for the simulated clock


def banner(text: str) -> None:
    print("\n" + "=" * 72)
    print(text)
    print("=" * 72)


def show(state, label: str) -> None:
    print(f"\n--- {label} ---")
    print(f"Q: {state['question']}")
    for s in state["retrieved"]:
        print(f"  [score {s.score:.3f}] {s.memory.text}")
        print(f"           {s.breakdown}")
    print(f"A: {state['answer']}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ollama", action="store_true",
                        help="use real Ollama LLM + embeddings")
    args = parser.parse_args()

    if args.ollama:
        embedder = OllamaEmbedder()
        doctor = OllamaDoctor()
        print("Mode: OLLAMA (real LLM + semantic embeddings)")
    else:
        embedder = HashingEmbedder()
        doctor = StubDoctor()
        print("Mode: STUB (deterministic, zero downloads)")

    store = MemoryStore(embedding_dim=embedder.dim)
    policy = RetrievalPolicy(store)
    agent = MemoryAgent(store, embedder, policy, doctor)
    night_shift = Consolidator(store)

    # ---------------------------------------------------------------- Day 0-1
    banner("DAY 0-1: first facts arrive")
    agent.ingest("The production cluster runs Kubernetes version 1.28.",
                 now=T0, importance=0.5)
    agent.ingest("Patient allergy: the deploy pipeline must never push on "
                 "Fridays -- change freeze policy.", now=T0, importance=0.95)
    agent.ingest("Team lunch was falafel on Tuesday.", now=T0, importance=0.1)
    agent.ingest("The staging cluster uses Ceph RBD for persistent volumes.",
                 now=T0 + 1 * DAY, importance=0.5)
    print(f"Chart size: {store.count()} memories")

    # ---------------------------------------------------------------- Day 2
    banner("DAY 2: first question -- only old facts exist")
    st = agent.ask("Which Kubernetes version does production run?",
                   now=T0 + 2 * DAY)
    show(st, "asked on day 2")

    # ---------------------------------------------------------------- Day 20
    banner("DAY 20: the world changed; new facts ACCUMULATE (old not deleted)")
    agent.ingest("Production was upgraded: the cluster now runs Kubernetes "
                 "version 1.31.", now=T0 + 20 * DAY, importance=0.6)
    agent.ingest("New: object storage moved from Ceph to MinIO for the "
                 "AI workloads.", now=T0 + 20 * DAY, importance=0.6)
    print(f"Chart size: {store.count()} memories (both K8s facts coexist)")

    # ---------------------------------------------------------------- Day 21
    banner("DAY 21: SAME question -- recency silently flips the winner")
    st = agent.ask("Which Kubernetes version does production run?",
                   now=T0 + 21 * DAY)
    show(st, "asked on day 21 -- compare the ranking to day 2")

    # ---------------------------------------------------------------- Day 22
    banner("DAY 22: importance armor -- old critical fact still surfaces")
    st = agent.ask("Is there anything I must know before deploying?",
                   now=T0 + 22 * DAY)
    show(st, "the day-0 change-freeze rule outranks fresher trivia")

    # ------------------------------------------------------- frequency build
    banner("DAY 23-25: one memory gets consulted repeatedly (frequency)")
    for d in (23, 24, 25):
        agent.ask("What storage does staging use for persistent volumes?",
                  now=T0 + d * DAY)
    print("(asked the staging-storage question three days in a row)")

    # ---------------------------------------------------------------- Day 30
    banner("DAY 30: night-shift consolidation")
    print(f"Before: {store.count('active')} active memories")
    archived = night_shift.run(now=T0 + 30 * DAY)
    for m in archived:
        print(f"  archived -> '{m.text}' "
              f"(stale + importance {m.importance} + never consulted)")
    print(f"After:  {store.count('active')} active, "
          f"{store.count('archived')} archived. Nothing deleted.")

    banner("DAY 30: post-consolidation sanity check")
    st = agent.ask("Which Kubernetes version does production run?",
                   now=T0 + 30 * DAY)
    show(st, "still correct, rack is thinner")

    print("\nDone. The caller only ever said ask() -- every re-ranking, "
          "decay,\nboost and archival decision fired silently underneath.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
