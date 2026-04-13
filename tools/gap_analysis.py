from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

import faiss
import numpy as np

logger = logging.getLogger(__name__)


def _load_paper_matrix(
    db_path: str | Path,
) -> tuple[list[int], np.ndarray] | tuple[list[int], None]:
    with sqlite3.connect(str(db_path)) as conn:
        cur = conn.cursor()
        cur.execute("SELECT id, embedding FROM papers WHERE embedding IS NOT NULL")
        rows = cur.fetchall()
    if len(rows) < 2:
        return [], None
    ids: list[int] = []
    vecs: list[np.ndarray] = []
    for pid, blob in rows:
        if not blob:
            continue
        v = np.frombuffer(blob, dtype=np.float32).copy()
        n = np.linalg.norm(v)
        if n == 0:
            continue
        v /= n
        ids.append(int(pid))
        vecs.append(v)
    if len(ids) < 2:
        return [], None
    mat = np.stack(vecs, axis=0).astype(np.float32)
    return ids, mat


def _edge_pairs(conn: sqlite3.Connection) -> set[tuple[int, int]]:
    cur = conn.cursor()
    cur.execute(
        "SELECT source_paper_id, target_paper_id FROM citations WHERE source_paper_id IS NOT NULL AND target_paper_id IS NOT NULL"
    )
    s: set[tuple[int, int]] = set()
    for a, b in cur.fetchall():
        if a is None or b is None:
            continue
        x, y = int(a), int(b)
        if x > y:
            x, y = y, x
        s.add((x, y))
    return s


def find_semantic_gaps_ann(
    db_path: str | Path,
    similarity_threshold: float = 0.72,
    neighbor_k: int = 20,
    max_report: int = 20,
) -> list[dict[str, Any]]:
    """High-similarity pairs without a citation edge — scalable via FAISS inner-product search."""
    ids, mat = _load_paper_matrix(db_path)
    if mat is None or len(ids) < 2:
        return []

    dim = mat.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(mat)

    k = min(neighbor_k + 1, len(ids))
    sims, neigh = index.search(mat, k)

    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        edges = _edge_pairs(conn)
        cur = conn.cursor()
        id_to_title: dict[int, str] = {}
        cur.execute("SELECT id, title FROM papers")
        for row in cur.fetchall():
            id_to_title[int(row[0])] = row[1]

    gaps: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    for i, pid_i in enumerate(ids):
        for j in range(1, k):
            col = int(neigh[i, j])
            sim = float(sims[i, j])
            if sim < similarity_threshold:
                break
            pid_j = ids[col]
            a, b = (pid_i, pid_j) if pid_i < pid_j else (pid_j, pid_i)
            if a == b:
                continue
            if (a, b) in seen:
                continue
            if (a, b) in edges:
                continue
            seen.add((a, b))
            gaps.append(
                {
                    "paper_1_id": a,
                    "paper_2_id": b,
                    "paper_1": id_to_title.get(a, ""),
                    "paper_2": id_to_title.get(b, ""),
                    "similarity": round(sim, 4),
                    "status": "No Citation Link (semantic neighbor)",
                }
            )

    gaps.sort(key=lambda x: x["similarity"], reverse=True)
    return gaps[:max_report]
