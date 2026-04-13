import logging
import sqlite3
from pathlib import Path
from typing import Any

from tools.config import db_path as configured_db_path
from tools.gap_analysis import find_semantic_gaps_ann
from tools.registry import registry, tool_error, tool_result

logger = logging.getLogger(__name__)


class LandscapeAnalyzer:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = str(db_path) if db_path is not None else str(configured_db_path())

    def _get_connection(self):
        return sqlite3.connect(self.db_path)

    def identify_canon(self, limit: int = 5) -> list[dict[str, Any]]:
        """Identify The Canon: high-centrality, high-weight nodes."""
        with self._get_connection() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute('''
                SELECT p.*, COUNT(c.id) as citation_count
                FROM papers p
                JOIN citations c ON p.id = c.target_paper_id
                GROUP BY p.id
                ORDER BY (COUNT(c.id) * p.weight) DESC
                LIMIT ?
            ''', (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def identify_frontier(self, limit: int = 5) -> list[dict[str, Any]]:
        """Identify The Frontier: high-relevance leaf nodes with few incoming citations."""
        with self._get_connection() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute('''
                SELECT p.*, COUNT(c.id) as citation_count
                FROM papers p
                LEFT JOIN citations c ON p.id = c.target_paper_id
                GROUP BY p.id
                HAVING citation_count < 2
                ORDER BY p.weight DESC
                LIMIT ?
            ''', (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def generate_conflict_report(self) -> list[dict[str, Any]]:
        """Identify Contradictory citation links."""
        with self._get_connection() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute('''
                SELECT c.id, p_src.title as source_title, p_tgt.title as target_title, c.context_snippet
                FROM citations c
                JOIN papers p_src ON c.source_paper_id = p_src.id
                JOIN papers p_tgt ON c.target_paper_id = p_tgt.id
                WHERE c.citation_type = 'Contradictory'
            ''')
            return [dict(row) for row in cursor.fetchall()]

    def perform_gap_analysis(
        self,
        similarity_threshold: float = 0.72,
        max_report: int = 20,
    ) -> list[dict[str, Any]]:
        """Semantic neighbors (FAISS) lacking a citation edge — scalable gap candidates."""
        return find_semantic_gaps_ann(
            self.db_path,
            similarity_threshold=similarity_threshold,
            max_report=max_report,
        )

    def analyze_research_landscape(
        self,
        canon_limit: int = 5,
        frontier_limit: int = 5,
        gap_similarity_threshold: float = 0.72,
        gap_max: int = 20,
    ) -> dict[str, Any]:
        """Run all analyses and return a complete landscape report."""
        return {
            "canon": self.identify_canon(canon_limit),
            "frontier": self.identify_frontier(frontier_limit),
            "conflicts": self.generate_conflict_report(),
            "gaps": self.perform_gap_analysis(
                similarity_threshold=gap_similarity_threshold,
                max_report=gap_max,
            ),
        }


# Global instance
analyzer = LandscapeAnalyzer()


def handle_analyze_research_landscape(args, **kwargs):
    try:
        report = analyzer.analyze_research_landscape(
            canon_limit=args.get("canon_limit", 5),
            frontier_limit=args.get("frontier_limit", 5),
            gap_similarity_threshold=float(args.get("gap_similarity_threshold", 0.72)),
            gap_max=int(args.get("gap_max", 20)),
        )
        return tool_result(success=True, landscape_report=report)
    except Exception as e:
        logger.error(f"Error analyzing landscape: {e}")
        return tool_error(str(e))


# Tool Registry
registry.register(
    name="analyze_research_landscape",
    toolset="academic_engine",
    schema={
        "type": "object",
        "properties": {
            "canon_limit": {"type": "integer", "default": 5},
            "frontier_limit": {"type": "integer", "default": 5},
            "gap_similarity_threshold": {
                "type": "number",
                "default": 0.72,
                "description": "Minimum cosine similarity for semantic gap candidates",
            },
            "gap_max": {"type": "integer", "default": 20},
        },
        "description": "Analyzes the academic knowledge graph: Canon, Frontier, Conflicts, and semantic gaps (FAISS neighbors without edges).",
    },
    handler=handle_analyze_research_landscape,
    emoji="🗺️"
)
