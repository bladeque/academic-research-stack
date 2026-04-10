import sqlite3
import logging
import json
import os
from typing import List, Dict, Any, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
from tools.registry import registry, tool_result, tool_error

logger = logging.getLogger(__name__)

class AcademicGraphManager:
    def __init__(self, db_path: str = "/home/ubuntu/.hermes/hermes-agent/academic_graph.db"):
        self.db_path = db_path
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self._init_db()

    def _get_connection(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # Papers table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS papers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    authors TEXT,
                    year INTEGER,
                    doi TEXT UNIQUE,
                    file_path TEXT,
                    source TEXT,
                    weight REAL DEFAULT 1.0,
                    embedding BLOB
                )
            ''')
            # Citations table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS citations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_paper_id INTEGER,
                    target_paper_id INTEGER,
                    citation_type TEXT, -- Supportive, Contradictory, Foundational
                    context_snippet TEXT,
                    FOREIGN KEY(source_paper_id) REFERENCES papers(id),
                    FOREIGN KEY(target_paper_id) REFERENCES papers(id)
                )
            ''')
            conn.commit()

    def add_paper(self, title: str, authors: str = None, year: int = None, 
                  doi: str = None, file_path: str = None, source: str = None, 
                  weight: float = 1.0, embedding: bytes = None) -> int:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute('''
                    INSERT INTO papers (title, authors, year, doi, file_path, source, weight, embedding)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (title, authors, year, doi, file_path, source, weight, embedding))
                conn.commit()
                return cursor.lastrowid
            except sqlite3.IntegrityError:
                # If DOI already exists, return that ID
                cursor.execute('SELECT id FROM papers WHERE doi = ?', (doi,))
                row = cursor.fetchone()
                return row[0] if row else -1

    def add_citation(self, source_id: int, target_id: int, 
                    citation_type: str = "Foundational", context_snippet: str = None):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO citations (source_paper_id, target_paper_id, citation_type, context_snippet)
                VALUES (?, ?, ?, ?)
            ''', (source_id, target_id, citation_type, context_snippet))
            conn.commit()

    def get_frontier(self, limit: int = 10) -> List[Dict[str, Any]]:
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
            embedding=args.get("embedding")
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
            "embedding": {"type": "string", "description": "Base64 encoded blob or bytes"}
        },
        "required": ["title"],
        "description": "Adds a paper to the academic knowledge graph.",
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
