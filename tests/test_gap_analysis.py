import sqlite3
import tempfile
from pathlib import Path

import numpy as np

from tools.gap_analysis import find_semantic_gaps_ann


def _unit_vec(n: int, i: int) -> bytes:
    v = np.zeros(n, dtype=np.float32)
    v[i] = 1.0
    return v.tobytes()


def test_faiss_gaps_find_similar_unlinked_pair() -> None:
    with tempfile.TemporaryDirectory() as d:
        db = Path(d) / "t.db"
        conn = sqlite3.connect(str(db))
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE papers (
                id INTEGER PRIMARY KEY,
                title TEXT,
                embedding BLOB
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE citations (
                id INTEGER PRIMARY KEY,
                source_paper_id INTEGER,
                target_paper_id INTEGER
            )
            """
        )
        dim = 8
        cur.execute(
            "INSERT INTO papers VALUES (1, 'a', ?), (2, 'b', ?), (3, 'c', ?)",
            (_unit_vec(dim, 0), _unit_vec(dim, 0), _unit_vec(dim, 1)),
        )
        conn.commit()
        conn.close()

        gaps = find_semantic_gaps_ann(db, similarity_threshold=0.99, neighbor_k=5, max_report=10)
        pairs = {(g["paper_1_id"], g["paper_2_id"]) for g in gaps}
        assert (1, 2) in pairs or (2, 1) in pairs
