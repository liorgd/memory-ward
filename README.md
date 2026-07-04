# memory-ward

**A tiered-memory agent where information only accumulates — yet retrieval stays sharp.**

Most RAG demos answer questions over a static corpus. Real agents live in a stream: facts keep arriving, the world changes, old truths get superseded but must not be lost. This project demonstrates the memory policy that makes that work — recency decay, frequency boosting, importance weighting and night-shift consolidation, all firing **silently** on every query. The caller only ever says `ask()`.

Built with **LangGraph** (agent loop), **sqlite-vec** (vector store), **Ollama** (LLM + embeddings in CI), and a policy layer written from scratch — because the policy *is* the point.

## What the demo proves

A 30-day simulated timeline (`demo.py`), verifiable in the [Actions run logs](../../actions):

| Day | Event | What it demonstrates |
|-----|-------|---------------------|
| 0–1 | First facts ingested | The chart starts thickening |
| 2 | "Which K8s version?" → **1.28** | Baseline retrieval |
| 20 | Upgrade fact arrives; **old fact not deleted** | Accumulation, not overwrite |
| 21 | Same question → **1.31** | The old fact has *higher similarity*, but recency silently flips the winner |
| 22 | "Anything before deploying?" → day-0 change-freeze rule surfaces | Importance is armor: critical old facts resist decay |
| 23–25 | One memory consulted daily | Consultation feeds tomorrow's frequency signal |
| 30 | Night-shift consolidation | Stale + unimportant + unconsulted → archived (never deleted); important old facts survive |

## The scoring formula

Two-stage retrieval — *retrieve wide, rerank narrow*:

1. **Stage 1 (the rack):** cosine similarity over sqlite-vec, top-20 candidates.
2. **Stage 2 (the silent nurse):** weighted re-score, top-3 handed to the LLM:

```
score = (w_rel · similarity + w_rec · recency + w_imp · importance + w_freq · frequency) / Σw

recency   = 0.5 ^ (age_days / half_life)          # exponential decay, half-life 7d
frequency = log(1 + accesses) / log(1 + max)      # log-scaled, ward-normalized
importance = fixed at write time, 0.0 … 1.0
```

The relevance + recency + importance sum follows the retrieval function of Stanford's Generative Agents (Park et al., 2023), extended with a frequency term in the spirit of MemGPT/Letta-style tiering.

**Consolidation** archives a memory only when *three conditions hold at once*: stale AND unimportant AND never consulted. Importance alone protects an old allergy-note-style fact forever. Archived memories leave retrieval but never leave the database.

## Architecture

```mermaid
graph LR
    Q[question + simulated clock] --> T[triage<br/>embed query]
    T --> R[retrieve<br/>2-stage policy scoring]
    R --> D[reason<br/>LLM answers from<br/>retrieved memories only]
    D --> M[memorize<br/>exchange becomes memory]
    R -.->|touch: access_count++| S[(sqlite + sqlite-vec)]
    M -.-> S
    N[consolidator<br/>night shift] -.->|archive stale trivia| S
```

Every component is behind an interface with two implementations:

| Role | Local / tests | CI (GitHub Actions) |
|------|--------------|---------------------|
| Embedder | `HashingEmbedder` (lexical, zero downloads) | `OllamaEmbedder` (nomic-embed-text) |
| LLM | `StubDoctor` (deterministic) | `OllamaDoctor` (llama3.2:1b) |

Swapping is one constructor argument. The memory system never knows which is on shift.

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests/ -v   # 6 policy tests
python demo.py               # stub mode, runs anywhere, no downloads

# with a local Ollama daemon:
ollama pull nomic-embed-text && ollama pull llama3.2:1b
python demo.py --ollama      # real LLM + semantic embeddings
```

CI runs both modes on every push — the full-stack demo output is public in the Actions logs.

## Design notes

- **Simulated clock**: `now` is a parameter everywhere, never `time.time()` inside the library. This makes 30 days of memory dynamics testable in 2 seconds and is the same discipline that makes the policy unit-testable at all.
- **Nothing is deleted**: consolidation flips a status flag. The chart is append-only; only the *serving set* shrinks.
- **Honest limitation**: in stub mode the lexical embedder can miss paraphrases (day 22 in stub logs shows the freeze rule surfacing third, not first — similarity is 0 for all candidates, so only the policy signals differentiate). The CI run with semantic embeddings resolves this; comparing the two logs is itself a nice illustration of what embeddings buy you.

## Why "ward"?

The design was developed against a hospital-ward analogy: a stateless doctor starting every shift cold (the LLM), a chart that only thickens (the store), a triage clerk filing pages (the embedder), a nurse silently weighing which pages to hand over (the policy), and a night-shift registrar who archives stale trivia but never touches the allergy line (the consolidator). The module docstrings keep the mapping explicit.
