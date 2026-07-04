"""The chart and the rack.

Ward analogy:
    The *chart* is the append-only record of everything ever written about
    a patient. It only thickens; nothing is torn out.
    The *rack* is the index that lets a doctor walking in cold find the
    relevant pages in seconds, instead of reading the chart cover to cover.

Implementation:
    SQLite holds the chart (every memory row, with its metadata stamps).
    sqlite-vec holds the rack (an embedding per memory, searchable by
    cosine distance).

Every memory carries the four stamps the retrieval policy needs:
    created_at    -- when it was written        (feeds *recency*)
    access_count  -- how often it was consulted (feeds *frequency*)
    last_accessed -- when it was last consulted
    importance    -- how much it mattered when written (feeds *importance*)
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass

import sqlite_vec


@dataclass
class Memory:
    """One page of the chart."""

    id: int
    text: str
    created_at: float  # unix seconds (the demo drives a simulated clock)
    access_count: int
    last_accessed: float
    importance: float  # 0.0 (trivia) .. 1.0 (critical)
    status: str  # 'active' | 'archived' | 'consolidated'


class MemoryStore:
    """The chart (rows) plus the rack (vector index), in one SQLite file."""

    def __init__(self, path: str = ":memory:", embedding_dim: int = 256):
        self.dim = embedding_dim
        self.db = sqlite3.connect(path)
        self.db.enable_load_extension(True)
        sqlite_vec.load(self.db)
        self.db.enable_load_extension(False)
        self._create_tables()

    def _create_tables(self) -> None:
        self.db.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                created_at REAL NOT NULL,
                access_count INTEGER NOT NULL DEFAULT 0,
                last_accessed REAL NOT NULL,
                importance REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'active'
            )
            """
        )
        self.db.execute(
            f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS memory_vectors USING vec0(
                memory_id INTEGER PRIMARY KEY,
                embedding FLOAT[{self.dim}]
            )
            """
        )
        self.db.commit()

    # ------------------------------------------------------------------ write
    def add(
        self,
        text: str,
        embedding: list[float],
        now: float,
        importance: float = 0.5,
    ) -> int:
        """Write a new page into the chart and file its card in the rack."""
        cur = self.db.execute(
            "INSERT INTO memories (text, created_at, access_count, last_accessed,"
            " importance, status) VALUES (?, ?, 0, ?, ?, 'active')",
            (text, now, now, importance),
        )
        memory_id = cur.lastrowid
        self.db.execute(
            "INSERT INTO memory_vectors (memory_id, embedding) VALUES (?, ?)",
            (memory_id, json.dumps(embedding)),
        )
        self.db.commit()
        return memory_id

    # ------------------------------------------------------------------- read
    def similarity_search(
        self, embedding: list[float], k: int = 20
    ) -> list[tuple[Memory, float]]:
        """Ask the rack: which pages are *about* this query?

        Returns (memory, similarity) pairs, similarity in [0, 1].
        This is stage one only -- 'retrieve wide'. The policy layer
        re-scores these with recency/frequency/importance ('rerank narrow').
        """
        rows = self.db.execute(
            """
            SELECT m.id, m.text, m.created_at, m.access_count, m.last_accessed,
                   m.importance, m.status, v.distance
            FROM memory_vectors v
            JOIN memories m ON m.id = v.memory_id
            WHERE v.embedding MATCH ? AND v.k = ? AND m.status = 'active'
            ORDER BY v.distance
            """,
            (json.dumps(embedding), k),
        ).fetchall()
        out = []
        for r in rows:
            mem = Memory(*r[:7])
            similarity = 1.0 - (r[7] ** 2) / 2.0  # cosine distance -> cosine sim
            out.append((mem, max(0.0, min(1.0, similarity))))
        return out

    def touch(self, memory_id: int, now: float) -> None:
        """Record that a page was consulted (drives the *frequency* signal)."""
        self.db.execute(
            "UPDATE memories SET access_count = access_count + 1,"
            " last_accessed = ? WHERE id = ?",
            (now, memory_id),
        )
        self.db.commit()

    def set_status(self, memory_id: int, status: str) -> None:
        self.db.execute(
            "UPDATE memories SET status = ? WHERE id = ?", (status, memory_id)
        )
        self.db.commit()

    def all_active(self) -> list[Memory]:
        rows = self.db.execute(
            "SELECT id, text, created_at, access_count, last_accessed,"
            " importance, status FROM memories WHERE status = 'active'"
        ).fetchall()
        return [Memory(*r) for r in rows]

    def count(self, status: str | None = None) -> int:
        if status:
            return self.db.execute(
                "SELECT COUNT(*) FROM memories WHERE status = ?", (status,)
            ).fetchone()[0]
        return self.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
