import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from tools.config import db_path as configured_db_path
from tools.identity import normalize_title, title_year_fuzzy_match
from tools.providers.models import ResolvedWork
from tools.registry import registry, tool_error, tool_result

logger = logging.getLogger(__name__)


class AcademicGraphManager:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = str(db_path) if db_path is not None else str(configured_db_path())
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._model = None
        self._init_db()

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer("all-MiniLM-L6-v2")
        return self._model

    def _get_connection(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS papers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    authors TEXT,
                    year INTEGER,
                    doi TEXT UNIQUE,
                    file_path TEXT,
                    source TEXT,
                    weight REAL DEFAULT 1.0,
                    embedding BLOB,
                    normalized_title TEXT,
                    openalex_id TEXT
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS citations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_paper_id INTEGER,
                    target_paper_id INTEGER,
                    citation_type TEXT,
                    context_snippet TEXT,
                    FOREIGN KEY(source_paper_id) REFERENCES papers(id),
                    FOREIGN KEY(target_paper_id) REFERENCES papers(id)
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS expansion_failures (
                    doi TEXT PRIMARY KEY,
                    reason TEXT,
                    attempts INTEGER DEFAULT 0,
                    updated_at TEXT
                )
                """
            )
            self._upgrade_schema(cursor)
            conn.commit()

    def _upgrade_schema(self, cursor: sqlite3.Cursor) -> None:
        cursor.execute("PRAGMA table_info(papers)")
        cols = {row[1] for row in cursor.fetchall()}
        for name, ddl in (
            ("normalized_title", "ALTER TABLE papers ADD COLUMN normalized_title TEXT"),
            ("openalex_id", "ALTER TABLE papers ADD COLUMN openalex_id TEXT"),
        ):
            if name not in cols:
                cursor.execute(ddl)
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_papers_norm_title ON papers(normalized_title)"
        )
        cursor.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_papers_openalex_unique
            ON papers(openalex_id) WHERE openalex_id IS NOT NULL AND trim(openalex_id) != ''
            """
        )
        cursor.execute(
            "SELECT id, title FROM papers WHERE normalized_title IS NULL OR normalized_title = ''"
        )
        for pid, title in cursor.fetchall():
            if title:
                cursor.execute(
                    "UPDATE papers SET normalized_title = ? WHERE id = ?",
                    (normalize_title(title), pid),
                )

    def _embedding_blob_for_text(self, text: str) -> bytes:
        vec = self.model.encode(text)
        return np.asarray(vec, dtype=np.float32).tobytes()

    def ensure_embedding(self, paper_id: int, abstract: str | None = None) -> None:
        with self._get_connection() as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute(
                "SELECT title, authors, year, embedding FROM papers WHERE id = ?", (paper_id,)
            )
            row = cur.fetchone()
            if not row:
                return
            if row["embedding"]:
                return
            parts = [row["title"] or ""]
            if row["authors"]:
                parts.append(str(row["authors"])[:800])
            if row["year"]:
                parts.append(str(row["year"]))
            if abstract:
                parts.append(abstract[:1200])
            blob = self._embedding_blob_for_text(". ".join(parts))
            cur.execute("UPDATE papers SET embedding = ? WHERE id = ?", (blob, paper_id))
            conn.commit()

    def find_existing_paper_id(
        self,
        title: str,
        authors: str | None,
        year: int | None,
        doi: str | None,
        openalex_id: str | None,
    ) -> int | None:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if doi:
                cursor.execute(
                    "SELECT id FROM papers WHERE lower(trim(doi)) = lower(trim(?)) LIMIT 1",
                    (doi,),
                )
                r = cursor.fetchone()
                if r:
                    return int(r[0])
            if openalex_id:
                cursor.execute(
                    "SELECT id FROM papers WHERE openalex_id = ? LIMIT 1", (openalex_id,)
                )
                r = cursor.fetchone()
                if r:
                    return int(r[0])
            nt = normalize_title(title)
            if len(nt) >= 14:
                cursor.execute(
                    "SELECT id FROM papers WHERE normalized_title = ? LIMIT 1",
                    (nt,),
                )
                r = cursor.fetchone()
                if r:
                    return int(r[0])
                cursor.execute("SELECT id, title, authors, year FROM papers")
                for pid, t, au, y in cursor.fetchall():
                    if title_year_fuzzy_match(title, str(t), year, y):
                        return int(pid)
        return None

    def upsert_from_resolved(
        self, work: ResolvedWork, source: str | None = None
    ) -> tuple[int, Literal["inserted", "existing", "merged"]]:
        existing = self.find_existing_paper_id(
            work.title,
            work.authors_display or None,
            work.year,
            work.doi,
            work.openalex_id,
        )
        if existing:
            self._enrich_existing(existing, work)
            return existing, "existing"

        nt = normalize_title(work.title)
        emb = self._embedding_blob_for_text(
            ". ".join(
                p
                for p in (
                    work.title,
                    (work.authors_display or "")[:800],
                    str(work.year) if work.year else "",
                    (work.abstract or "")[:1200],
                )
                if p
            )
        )
        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    """
                    INSERT INTO papers (title, authors, year, doi, file_path, source, weight, embedding,
                        normalized_title, openalex_id)
                    VALUES (?, ?, ?, ?, NULL, ?, 1.0, ?, ?, ?)
                    """,
                    (
                        work.title,
                        work.authors_display,
                        work.year,
                        work.doi,
                        source,
                        emb,
                        nt,
                        work.openalex_id,
                    ),
                )
                conn.commit()
                return int(cursor.lastrowid), "inserted"
            except sqlite3.IntegrityError:
                cursor.execute(
                    "SELECT id FROM papers WHERE doi = ? OR openalex_id = ? LIMIT 1",
                    (work.doi, work.openalex_id),
                )
                row = cursor.fetchone()
                if row:
                    pid = int(row[0])
                    self._enrich_existing(pid, work)
                    return pid, "merged"
                raise

    def _enrich_existing(self, paper_id: int, work: ResolvedWork) -> None:
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT doi, openalex_id, authors, year FROM papers WHERE id = ?", (paper_id,)
            )
            row = cur.fetchone()
            if not row:
                return
            doi, oa, auth, yr = row
            updates: list[str] = []
            vals: list[Any] = []
            if work.doi and not doi:
                updates.append("doi = ?")
                vals.append(work.doi)
            if work.openalex_id and not oa:
                updates.append("openalex_id = ?")
                vals.append(work.openalex_id)
            if work.authors_display and (not auth or len(work.authors_display) > len(auth or "")):
                updates.append("authors = ?")
                vals.append(work.authors_display)
            if work.year and not yr:
                updates.append("year = ?")
                vals.append(work.year)
            if updates:
                vals.append(paper_id)
                cur.execute(
                    f"UPDATE papers SET {', '.join(updates)} WHERE id = ?",
                    vals,
                )
                conn.commit()

    def record_expansion_failure(self, doi: str, reason: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT attempts FROM expansion_failures WHERE doi = ?", (doi,))
            row = cur.fetchone()
            att = int(row[0]) + 1 if row else 1
            cur.execute(
                """
                INSERT INTO expansion_failures (doi, reason, attempts, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(doi) DO UPDATE SET
                  reason = excluded.reason,
                  attempts = excluded.attempts,
                  updated_at = excluded.updated_at
                """,
                (doi, reason[:500], att, now),
            )
            conn.commit()

    def should_skip_expansion(self, doi: str, max_attempts: int = 4) -> bool:
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT attempts FROM expansion_failures WHERE doi = ?", (doi,)
            )
            row = cur.fetchone()
            if not row:
                return False
            return int(row[0]) >= max_attempts

    def add_paper(
        self,
        title: str,
        authors: str | None = None,
        year: int | None = None,
        doi: str | None = None,
        file_path: str | None = None,
        source: str | None = None,
        weight: float = 1.0,
        embedding: bytes | None = None,
        openalex_id: str | None = None,
    ) -> int:
        nt = normalize_title(title)
        existing = self.find_existing_paper_id(title, authors, year, doi, openalex_id)
        if existing is not None:
            return existing
        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    """
                    INSERT INTO papers (title, authors, year, doi, file_path, source, weight, embedding,
                        normalized_title, openalex_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        title,
                        authors,
                        year,
                        doi,
                        file_path,
                        source,
                        weight,
                        embedding,
                        nt,
                        openalex_id,
                    ),
                )
                conn.commit()
                pid = int(cursor.lastrowid)
                if not embedding:
                    self.ensure_embedding(pid)
                return pid
            except sqlite3.IntegrityError:
                cursor.execute(
                    "SELECT id FROM papers WHERE doi = ? OR openalex_id = ? LIMIT 1",
                    (doi, openalex_id),
                )
                row = cursor.fetchone()
                return int(row[0]) if row else -1

    def add_citation(
        self,
        source_id: int,
        target_id: int,
        citation_type: str = "Foundational",
        context_snippet: str | None = None,
    ) -> None:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO citations (source_paper_id, target_paper_id, citation_type, context_snippet)
                VALUES (?, ?, ?, ?)
            ''', (source_id, target_id, citation_type, context_snippet))
            conn.commit()

    def get_frontier(self, limit: int = 10) -> list[dict[str, Any]]:
        """
        Retrieves papers that have been added but not yet fully processed 
        (e.g., high weight or recently added with no citations analyzed).
        """
        with self._get_connection() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            # Diversity Penalty: Penalize papers that are already highly central (cited by many)
            # Calculate centrality as count of incoming citations
            cursor.execute('''
                SELECT p.*, COUNT(c.id) as citation_count 
                FROM papers p
                LEFT JOIN citations c ON p.id = c.target_paper_id
                GROUP BY p.id
                ORDER BY (p.weight / (1.0 + COUNT(c.id))) DESC, p.id DESC
                LIMIT ?
            ''', (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def calculate_semantic_similarity(self, query_text: str, paper_embedding: bytes) -> float:
        """Calculates cosine similarity between a query and a paper's embedding."""
        if not paper_embedding:
            return 0.0
        
        query_emb = self.model.encode(query_text)
        paper_emb = np.frombuffer(paper_embedding, dtype=np.float32)
        
        # Ensure embeddings are same length (all-MiniLM-L6-v2 is 384)
        if len(query_emb) != len(paper_emb):
            return 0.0
            
        norm_q = np.linalg.norm(query_emb)
        norm_p = np.linalg.norm(paper_emb)
        if norm_q == 0 or norm_p == 0:
            return 0.0
            
        return float(np.dot(query_emb, paper_emb) / (norm_q * norm_p))

    def update_paper_weight_by_similarity(self, query_text: str):
        """Prioritize papers in the frontier based on semantic similarity to core query."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT id, embedding FROM papers')
            papers = cursor.fetchall()
            
            for p_id, emb in papers:
                sim = self.calculate_semantic_similarity(query_text, emb)
                # Update weight to incorporate semantic similarity
                cursor.execute('UPDATE papers SET weight = weight + ? WHERE id = ?', (sim, p_id))
            conn.commit()

# Global instance
graph_manager = AcademicGraphManager()

def handle_add_paper(args, **kwargs):
    try:
        paper_id = graph_manager.add_paper(
            title=args.get("title"),
            authors=args.get("authors"),
            year=args.get("year"),
            doi=args.get("doi"),
            file_path=args.get("file_path"),
            source=args.get("source"),
            weight=args.get("weight", 1.0),
            embedding=args.get("embedding"),
            openalex_id=args.get("openalex_id"),
        )
        return tool_result(success=True, paper_id=paper_id)
    except Exception as e:
        return tool_error(str(e))

def handle_add_citation(args, **kwargs):
    try:
        graph_manager.add_citation(
            source_id=args.get("source_paper_id"),
            target_id=args.get("target_paper_id"),
            citation_type=args.get("citation_type", "Foundational"),
            context_snippet=args.get("context_snippet")
        )
        return tool_result(success=True)
    except Exception as e:
        return tool_error(str(e))

def handle_get_frontier(args, **kwargs):
    try:
        limit = args.get("limit", 10)
        frontier = graph_manager.get_frontier(limit)
        return tool_result(success=True, frontier=frontier)
    except Exception as e:
        return tool_error(str(e))

# Tool Registry
registry.register(
    name="academic_graph_add_paper",
    toolset="academic_engine",
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "authors": {"type": "string"},
            "year": {"type": "integer"},
            "doi": {"type": "string"},
            "file_path": {"type": "string"},
            "source": {"type": "string"},
            "weight": {"type": "number"},
            "embedding": {"type": "string", "description": "Base64 encoded blob or bytes"},
            "openalex_id": {"type": "string"},
        },
        "required": ["title"],
        "description": "Adds a deduplicated paper (DOI/OpenAlex/title fuzzy) to the knowledge graph.",
    },
    handler=handle_add_paper,
    emoji="📄"
)

registry.register(
    name="academic_graph_add_citation",
    toolset="academic_engine",
    schema={
        "type": "object",
        "properties": {
            "source_paper_id": {"type": "integer"},
            "target_paper_id": {"type": "integer"},
            "citation_type": {"type": "string", "enum": ["Supportive", "Contradictory", "Foundational"]},
            "context_snippet": {"type": "string"},
        },
        "required": ["source_paper_id", "target_paper_id"],
        "description": "Adds a citation link between two papers in the graph.",
    },
    handler=handle_add_citation,
    emoji="🔗"
)

registry.register(
    name="academic_graph_get_frontier",
    toolset="academic_engine",
    schema={
        "type": "object",
        "properties": {
            "limit": {"type": "integer", "default": 10},
        },
        "description": "Retrieves the current 'frontier' of papers to process.",
    },
    handler=handle_get_frontier,
    emoji="🔭"
)
