"""The agent's long-term memory store.

Concept map (how this file relates to long-term memory research):

- LONG-TERM MEMORY = persistence. Memories live in SQLite, outside the
  model's context window, so they survive the end of a session. The context
  window is the agent's *working memory*; these tables are its long-term
  store.

- TWO MEMORY TYPES, two tables, two write disciplines:

  * SEMANTIC memory (`memories`): distilled, timeless third-person facts
    ("User prefers Python"). Facts can become false, so writes go through
    a consolidation pass (duplicate / update / new — see main.py) and rows
    are overwritten in place when the truth changes.

  * EPISODIC memory (`episodes`): dated records of what happened in a
    session ("On Aug 14 the user rehearsed the demo..."). History cannot
    become false, so episodes are APPEND-ONLY — no judge, no updates.
    That asymmetry is the practical reason the episodic/semantic
    distinction matters at all.

  Procedural memory (learned workflows) is deliberately out of scope.

- ENCODING = embedding on write. Every fact and every episode summary is
  stored with an embedding vector, the representation that later makes
  associative retrieval possible.

- RETRIEVAL = RAG over the memory store. recall()/recall_all() embed the
  query and rank stored rows by cosine similarity, returning only the
  top-k relevant ones. This is retrieval-augmented generation applied to
  self-generated memories instead of external documents, and it is what
  keeps the context from growing with the size of the store.

- FRESHNESS = updates in place (semantic only). Facts carry
  created_at/updated_at, and update() lets a newer version of the truth
  overwrite a stale row (re-embedding it) instead of accumulating
  contradictions. Whether something *is* a contradiction needs language
  understanding, so that decision lives with the LLM in main.py; this
  file only executes the verdict.
"""

import sqlite3
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

DB_PATH = Path(__file__).parent / "memory.db"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# Retrieval tuning: how many rows may enter the context per query, and the
# minimum cosine similarity to count as "relevant". bge scores cluster
# around ~0.5 even for unrelated text, so the floor is deliberately loose —
# top-k does most of the real filtering.
TOP_K = 5
MIN_SIMILARITY = 0.4


class MemoryStore:
    def __init__(self, db_path: Path = DB_PATH):
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                summary TEXT NOT NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT NOT NULL DEFAULT (datetime('now')),
                embedding BLOB
            )
            """
        )
        # Lightweight migrations for databases created by earlier phases.
        columns = [r[1] for r in self.conn.execute("PRAGMA table_info(memories)")]
        if "embedding" not in columns:  # pre-Phase 2 DB
            self.conn.execute("ALTER TABLE memories ADD COLUMN embedding BLOB")
        if "updated_at" not in columns:  # pre-Phase 4 DB
            self.conn.execute("ALTER TABLE memories ADD COLUMN updated_at TEXT")
            self.conn.execute(
                "UPDATE memories SET updated_at = created_at WHERE updated_at IS NULL"
            )
        self.conn.commit()
        # Persistent cache dir — fastembed's default is the OS temp folder,
        # which Windows disk cleanup wipes (forcing a ~100 MB re-download).
        cache_dir = Path.home() / ".cache" / "fastembed"
        self.embedder = TextEmbedding(EMBEDDING_MODEL, cache_dir=str(cache_dir))
        self._backfill_embeddings()

    def _backfill_embeddings(self) -> None:
        """Encode facts saved before the embedding column existed (Phase 1)."""
        rows = self.conn.execute(
            "SELECT id, fact FROM memories WHERE embedding IS NULL"
        ).fetchall()
        if not rows:
            return
        vectors = self.embedder.embed([fact for _, fact in rows])
        for (mem_id, _), vector in zip(rows, vectors):
            self.conn.execute(
                "UPDATE memories SET embedding = ? WHERE id = ?",
                (np.asarray(vector, dtype=np.float32).tobytes(), mem_id),
            )
        self.conn.commit()

    def _embed(self, texts: list[str]) -> list[bytes]:
        """Encode texts into the stored vector format (float32 bytes)."""
        return [
            np.asarray(v, dtype=np.float32).tobytes()
            for v in self.embedder.embed(texts)
        ]

    # --- writing (memory formation) ------------------------------------

    def save(self, facts: list[str]) -> None:
        """Insert brand-new semantic facts, encoding each with its embedding."""
        self.conn.executemany(
            "INSERT INTO memories (fact, embedding, updated_at)"
            " VALUES (?, ?, datetime('now'))",
            list(zip(facts, self._embed(facts))),
        )
        self.conn.commit()

    def update(self, mem_id: int, fact: str) -> None:
        """Overwrite a stale fact with its newer version (freshness).

        The row keeps its id and created_at (when we first learned about
        this topic) but gets new text, a new embedding, and a new
        updated_at (when the truth last changed).
        """
        self.conn.execute(
            "UPDATE memories SET fact = ?, embedding = ?,"
            " updated_at = datetime('now') WHERE id = ?",
            (fact, self._embed([fact])[0], mem_id),
        )
        self.conn.commit()

    def touch(self, mem_id: int) -> None:
        """Mark a fact as re-confirmed just now, without changing it."""
        self.conn.execute(
            "UPDATE memories SET updated_at = datetime('now') WHERE id = ?",
            (mem_id,),
        )
        self.conn.commit()

    def save_episode(self, summary: str, started_at: str) -> None:
        """Record what happened this session. Episodes are append-only:
        unlike facts, history can't become false, so there is no
        consolidation pass and no update path."""
        self.conn.execute(
            "INSERT INTO episodes (summary, started_at, embedding) VALUES (?, ?, ?)",
            (summary, started_at, self._embed([summary])[0]),
        )
        self.conn.commit()

    # --- reading (retrieval) --------------------------------------------

    def all(self) -> list[tuple[int, str, str, str]]:
        """Every stored fact with timestamps — for inspection, not prompts."""
        return self.conn.execute(
            "SELECT id, fact, created_at, updated_at FROM memories ORDER BY id"
        ).fetchall()

    def all_episodes(self) -> list[tuple[int, str, str]]:
        """Every episode, oldest first — for inspection, not prompts."""
        return self.conn.execute(
            "SELECT id, summary, ended_at FROM episodes ORDER BY id"
        ).fetchall()

    def latest_episode(self) -> tuple[str, str] | None:
        """(summary, ended_at) of the most recent session, if any.

        Injected at startup so the agent can open with continuity —
        the one episodic read that is recency-based, not similarity-based.
        """
        row = self.conn.execute(
            "SELECT summary, ended_at FROM episodes ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return row

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

    def episode_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]

    def _rank(
        self, query: str, rows: list[tuple[int, str, bytes]]
    ) -> list[tuple[int, str, float]]:
        """Rank (id, text, embedding) rows by cosine similarity (RAG core).

        The query is embedded with bge's "search query" prefix (query_embed),
        then compared against every row vector in one matrix multiplication.
        Fine at this scale; a vector index (e.g. pgvector) would replace
        this loop if the store grew to millions of rows.
        """
        if not rows:
            return []
        query_vec = np.asarray(
            next(iter(self.embedder.query_embed(query))), dtype=np.float32
        )
        query_vec /= np.linalg.norm(query_vec)
        matrix = np.stack([np.frombuffer(emb, dtype=np.float32) for _, _, emb in rows])
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        similarities = matrix @ query_vec
        order = np.argsort(similarities)[::-1]
        return [(rows[i][0], rows[i][1], float(similarities[i])) for i in order]

    def _fact_rows(self) -> list[tuple[int, str, bytes]]:
        return self.conn.execute(
            "SELECT id, fact, embedding FROM memories WHERE embedding IS NOT NULL"
        ).fetchall()

    def recall(
        self,
        query: str,
        top_k: int = TOP_K,
        min_similarity: float | None = MIN_SIMILARITY,
    ) -> list[tuple[str, float]]:
        """Top-k semantic facts relevant to the query.

        Pass min_similarity=None to rank without a relevance floor.
        """
        floor = -1.0 if min_similarity is None else min_similarity
        return [
            (fact, score)
            for _, fact, score in self._rank(query, self._fact_rows())[:top_k]
            if score >= floor
        ]

    def recall_all(
        self,
        query: str,
        top_k: int = TOP_K,
        min_similarity: float | None = MIN_SIMILARITY,
    ) -> list[dict]:
        """Rank facts AND episodes together; the agent's recall tool.

        Both memory types live in the same embedding space, so one query
        searches both — results are labeled so the model (and the user)
        can tell a timeless fact from a dated event.
        """
        floor = -1.0 if min_similarity is None else min_similarity
        results = [
            {"type": "fact", "text": fact, "similarity": score}
            for _, fact, score in self._rank(query, self._fact_rows())
            if score >= floor
        ]
        episode_rows = self.conn.execute(
            "SELECT id, summary, embedding, ended_at FROM episodes"
            " WHERE embedding IS NOT NULL"
        ).fetchall()
        dates = {row[0]: row[3] for row in episode_rows}
        results += [
            {"type": "episode", "text": summary, "date": dates[ep_id], "similarity": score}
            for ep_id, summary, score in self._rank(
                query, [(r[0], r[1], r[2]) for r in episode_rows]
            )
            if score >= floor
        ]
        results.sort(key=lambda r: r["similarity"], reverse=True)
        return results[:top_k]

    def find_similar(
        self, fact: str, top_k: int = 3, min_similarity: float = 0.6
    ) -> list[tuple[int, str, float]]:
        """Candidate FACTS that might duplicate or contradict a new fact.

        Used by the freshness pass before an insert. Searches semantic
        memory only — episodes are append-only history and never conflict
        with a new fact. A tighter floor than recall(), because we only
        care about near-matches, and ids are returned so the caller can
        overwrite a specific row.
        """
        return [
            (mem_id, fact_text, score)
            for mem_id, fact_text, score in self._rank(fact, self._fact_rows())[:top_k]
            if score >= min_similarity
        ]

    def close(self) -> None:
        self.conn.close()
