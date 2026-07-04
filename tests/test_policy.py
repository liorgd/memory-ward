"""Tests for the memory policy layer -- the scoring math and the night shift."""

from memory_ward import (
    Consolidator,
    HashingEmbedder,
    MemoryStore,
    PolicyWeights,
    RetrievalPolicy,
)

DAY = 86400.0
T0 = 1_750_000_000.0


def make_ward(dim: int = 256):
    emb = HashingEmbedder(dim=dim)
    store = MemoryStore(embedding_dim=dim)
    policy = RetrievalPolicy(store)
    return emb, store, policy


def test_recency_flips_ranking_between_conflicting_facts():
    """Same topic, two facts 20 days apart: the fresh one must win."""
    emb, store, policy = make_ward()
    store.add("production runs Kubernetes version 1.28",
              emb.embed("production runs Kubernetes version 1.28"),
              now=T0, importance=0.5)
    store.add("production runs Kubernetes version 1.31",
              emb.embed("production runs Kubernetes version 1.31"),
              now=T0 + 20 * DAY, importance=0.5)

    q = emb.embed("which Kubernetes version does production run")
    top = policy.retrieve(q, now=T0 + 21 * DAY, k=2)
    assert "1.31" in top[0].memory.text
    assert top[0].recency > top[1].recency


def test_importance_protects_old_critical_memory():
    """An old high-importance fact must outrank fresh trivia on its topic."""
    emb, store, policy = make_ward()
    store.add("deploy freeze: never deploy on Fridays",
              emb.embed("deploy freeze: never deploy on Fridays"),
              now=T0, importance=0.95)
    store.add("deploy dashboard got a new color theme",
              emb.embed("deploy dashboard got a new color theme"),
              now=T0 + 25 * DAY, importance=0.1)

    q = emb.embed("anything important about deploy policy")
    top = policy.retrieve(q, now=T0 + 26 * DAY, k=2)
    assert "freeze" in top[0].memory.text


def test_frequency_signal_grows_with_consultation():
    """Retrieving a memory must raise its access_count (touch side effect)."""
    emb, store, policy = make_ward()
    mid = store.add("staging uses Ceph RBD volumes",
                    emb.embed("staging uses Ceph RBD volumes"),
                    now=T0, importance=0.5)
    q = emb.embed("what storage does staging use")
    for i in range(3):
        policy.retrieve(q, now=T0 + i * DAY, k=1)
    mem = [m for m in store.all_active() if m.id == mid][0]
    assert mem.access_count == 3


def test_recency_decay_halves_at_half_life():
    emb, store, _ = make_ward()
    w = PolicyWeights(recency_half_life_days=7.0)
    policy = RetrievalPolicy(store, w)
    store.add("some fact", emb.embed("some fact"), now=T0, importance=0.5)
    mem = store.all_active()[0]
    assert abs(policy._recency(mem, T0) - 1.0) < 1e-9
    assert abs(policy._recency(mem, T0 + 7 * DAY) - 0.5) < 1e-9
    assert abs(policy._recency(mem, T0 + 14 * DAY) - 0.25) < 1e-9


def test_consolidation_archives_only_triple_condition():
    """Stale AND unimportant AND unconsulted -> archived. Anything less: kept."""
    emb, store, policy = make_ward()
    store.add("team lunch was falafel",  # stale + trivial + unconsulted
              emb.embed("team lunch was falafel"), now=T0, importance=0.1)
    store.add("allergy: change freeze on Fridays",  # stale but IMPORTANT
              emb.embed("allergy: change freeze on Fridays"),
              now=T0, importance=0.95)
    consolidator = Consolidator(store, stale_after_days=14)
    archived = consolidator.run(now=T0 + 30 * DAY)

    assert len(archived) == 1
    assert "falafel" in archived[0].text
    active_texts = [m.text for m in store.all_active()]
    assert any("freeze" in t for t in active_texts)


def test_archived_memories_leave_retrieval_but_not_the_chart():
    emb, store, policy = make_ward()
    store.add("old trivia", emb.embed("old trivia"), now=T0, importance=0.1)
    Consolidator(store, stale_after_days=1).run(now=T0 + 5 * DAY)
    assert store.count() == 1          # chart never shrinks
    assert store.count("active") == 0  # rack no longer serves it
    assert policy.retrieve(emb.embed("old trivia"), now=T0 + 5 * DAY) == []
