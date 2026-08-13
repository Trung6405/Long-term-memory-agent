"""SQLite-backed long-term memory with embedding-based semantic retrieval.

Facts are stored with an embedding (fastembed, BAAI/bge-small-en-v1.5).
Retrieval embeds the query and returns the top-k most cosine-similar facts,
so only memories relevant to the current question reach the model's context.
"""

import sqlite3
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

DB_PATH = Path(__file__).parent / "memory.db"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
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
        columns = [r[1] for r in self.conn.execute("PRAGMA table_info(memories)")]
        if "embedding" not in columns:
            self.conn.execute("ALTER TABLE memories ADD COLUMN embedding BLOB")
        self.conn.commit()
        # Persistent cache dir — fastembed's default is the OS temp folder,
        # which Windows disk cleanup wipes (forcing a ~100 MB re-download).
        cache_dir = Path.home() / ".cache" / "fastembed"
        self.embedder = TextEmbedding(EMBEDDING_MODEL, cache_dir=str(cache_dir))
        self._backfill_embeddings()

    def _backfill_embeddings(self) -> None:
        """Embed facts saved before the embedding column existed (Phase 1)."""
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

    def save(self, facts: list[str]) -> None:
        vectors = self.embedder.embed(facts)
        self.conn.executemany(
            "INSERT INTO memories (fact, embedding) VALUES (?, ?)",
            [
                (fact, np.asarray(vector, dtype=np.float32).tobytes())
                for fact, vector in zip(facts, vectors)
            ],
        )
        self.conn.commit()

    def all(self) -> list[tuple[int, str]]:
        return self.conn.execute(
            "SELECT id, fact FROM memories ORDER BY id"
        ).fetchall()

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

    def recall(
        self,
        query: str,
        top_k: int = TOP_K,
        min_similarity: float | None = MIN_SIMILARITY,
    ) -> list[tuple[str, float]]:
        """Return up to top_k (fact, similarity) pairs most relevant to query.

        Pass min_similarity=None to rank without a relevance floor.
        """
        rows = self.conn.execute(
            "SELECT fact, embedding FROM memories WHERE embedding IS NOT NULL"
        ).fetchall()
        if not rows:
            return []
        # query_embed applies the bge "search query" prefix for better matching
        query_vec = np.asarray(
            next(iter(self.embedder.query_embed(query))), dtype=np.float32
        )
        query_vec /= np.linalg.norm(query_vec)
        matrix = np.stack([np.frombuffer(emb, dtype=np.float32) for _, emb in rows])
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        similarities = matrix @ query_vec
        ranked = np.argsort(similarities)[::-1][:top_k]
        floor = -1.0 if min_similarity is None else min_similarity
        return [
            (rows[i][0], float(similarities[i]))
            for i in ranked
            if similarities[i] >= floor
        ]

    def close(self) -> None:
        self.conn.close()
