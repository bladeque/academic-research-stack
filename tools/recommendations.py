from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

_MODES = frozenset({"survey", "gaps", "contradictions", "expand_seeds"})


def _cosine_dense(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _mmr_select(
    candidates: list[dict[str, Any]],
    query_emb: np.ndarray,
    emb_by_id: dict[int, np.ndarray],
    top_k: int,
    lambda_param: float,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    pool = list(candidates)
    while pool and len(selected) < top_k:
        best_i = -1
        best_score = -1e9
        for i, c in enumerate(pool):
            pid = c["paper_id"]
            emb = emb_by_id.get(pid)
            if emb is None:
                continue
            rel = _cosine_dense(query_emb, emb)
            div = 0.0
            if selected:
                div = max(_cosine_dense(emb, emb_by_id[s["paper_id"]]) for s in selected if s["paper_id"] in emb_by_id)
            score = lambda_param * rel - (1.0 - lambda_param) * div
            if score > best_score:
                best_score = score
                best_i = i
        if best_i < 0:
            break
        selected.append(pool.pop(best_i))
    return selected


class ResearchRecommender:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _load_indegrees(self) -> dict[int, int]:
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT target_paper_id, COUNT(*) FROM citations
                WHERE target_paper_id IS NOT NULL GROUP BY target_paper_id
                """
            )
            return {int(r[0]): int(r[1]) for r in cur.fetchall()}

    def _load_papers(
        self, require_embedding: bool = True
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            q = "SELECT id, title, authors, year, weight, embedding FROM papers"
            if require_embedding:
                q += " WHERE embedding IS NOT NULL"
            cur.execute(q)
            return [dict(r) for r in cur.fetchall()]

    def _encode_query(self, model: Any, query: str) -> np.ndarray:
        return np.asarray(model.encode(query), dtype=np.float32)

    def recommend(
        self,
        model: Any,
        query: str,
        mode: str,
        top_k: int = 10,
        seed_paper_ids: list[int] | None = None,
        lambda_mmr: float = 0.75,
        current_year: int = 2026,
    ) -> list[dict[str, Any]]:
        if mode not in _MODES:
            raise ValueError(f"Invalid mode {mode!r}; expected one of {sorted(_MODES)}")
        seed_paper_ids = seed_paper_ids or []
        papers = self._load_papers(require_embedding=True)
        if not papers:
            return []

        indeg = self._load_indegrees()
        max_in = max(indeg.values(), default=1)

        emb_by_id: dict[int, np.ndarray] = {}
        rows: list[dict[str, Any]] = []
        for p in papers:
            blob = p.get("embedding")
            if not blob:
                continue
            emb = np.frombuffer(blob, dtype=np.float32)
            pid = int(p["id"])
            emb_by_id[pid] = emb
            rows.append(p | {"paper_id": pid})

        q_emb = self._encode_query(model, query)

        if mode == "contradictions":
            rows = [r for r in rows if self._in_conflict_set(int(r["paper_id"]))]
            if not rows:
                return []

        if mode == "expand_seeds" and seed_paper_ids:
            neigh = self._one_hop_neighbors(set(seed_paper_ids))
            rows = [r for r in rows if int(r["paper_id"]) in neigh]

        if mode == "gaps":
            from tools.gap_analysis import find_semantic_gaps_ann

            gaps = find_semantic_gaps_ann(self.db_path, max_report=40)
            gap_ids = set()
            for g in gaps:
                gap_ids.add(int(g["paper_1_id"]))
                gap_ids.add(int(g["paper_2_id"]))
            rows = [r for r in rows if int(r["paper_id"]) in gap_ids]
            if not rows:
                return []

        scored: list[dict[str, Any]] = []
        for r in rows:
            pid = int(r["paper_id"])
            emb = emb_by_id.get(pid)
            if emb is None:
                continue
            s_sem = _cosine_dense(q_emb, emb)
            ic = indeg.get(pid, 0)
            s_cent = math.log(1 + ic) / math.log(1 + max_in)
            year = r.get("year")
            s_rec = 0.5
            if isinstance(year, int):
                s_rec = max(0.0, min(1.0, (year - 1990) / max(1, current_year - 1990)))

            if mode == "survey":
                w_sem, w_cent, w_rec = 0.45, 0.4, 0.15
            elif mode == "gaps":
                w_sem, w_cent, w_rec = 0.55, 0.2, 0.25
            elif mode == "contradictions":
                w_sem, w_cent, w_rec = 0.6, 0.35, 0.05
            else:
                w_sem, w_cent, w_rec = 0.5, 0.25, 0.25

            score = w_sem * s_sem + w_cent * s_cent + w_rec * s_rec
            reasons = [
                f"Semantic alignment to query: {s_sem:.2f}",
                f"Graph centrality (incoming citations): {s_cent:.2f} ({ic} edges)",
            ]
            if isinstance(year, int):
                reasons.append(f"Recency weight: {s_rec:.2f} (year {year})")
            scored.append(
                {
                    "paper_id": pid,
                    "title": r.get("title"),
                    "year": year,
                    "score": round(score, 5),
                    "components": {
                        "semantic": round(s_sem, 4),
                        "centrality": round(s_cent, 4),
                        "recency": round(s_rec, 4),
                    },
                    "reasons": reasons,
                }
            )

        scored.sort(key=lambda x: x["score"], reverse=True)
        top_pool = scored[: max(top_k * 4, 40)]
        picked = _mmr_select(top_pool, q_emb, emb_by_id, top_k, lambda_mmr)
        return picked[:top_k]

    def _in_conflict_set(self, paper_id: int) -> bool:
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT 1 FROM citations
                WHERE citation_type = 'Contradictory'
                  AND (source_paper_id = ? OR target_paper_id = ?)
                LIMIT 1
                """,
                (paper_id, paper_id),
            )
            return cur.fetchone() is not None

    def _one_hop_neighbors(self, seeds: set[int]) -> set[int]:
        out = set(seeds)
        with self._conn() as conn:
            cur = conn.cursor()
            for s in seeds:
                cur.execute(
                    "SELECT target_paper_id FROM citations WHERE source_paper_id = ?",
                    (s,),
                )
                for (t,) in cur.fetchall():
                    if t is not None:
                        out.add(int(t))
                cur.execute(
                    "SELECT source_paper_id FROM citations WHERE target_paper_id = ?",
                    (s,),
                )
                for (t,) in cur.fetchall():
                    if t is not None:
                        out.add(int(t))
        return out
