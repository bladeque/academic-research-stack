import sqlite3
import logging
import numpy as np
from typing import List, Dict, Any
from tools.registry import registry, tool_result, tool_error
from tools.academic_graph import graph_manager

logger = logging.getLogger(__name__)


class LandscapeAnalyzer:
    def __init__(self, db_path: str = "/home/ubuntu/.hermes/hermes-agent/academic_graph.db"):
        self.db_path = db_path

    def _get_connection(self):
        return sqlite3.connect(self.db_path)

    def identify_canon(self, limit: int = 5) -> List[Dict[str, Any]]:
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

    def identify_frontier(self, limit: int = 5) -> List[Dict[str, Any]]:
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

    def generate_conflict_report(self) -> List[Dict[str, Any]]:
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

    def perform_gap_analysis(self) -> List[Dict[str, Any]]:
        """Find semantically similar papers that have no citation link (potential research gaps)."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT id, title, embedding FROM papers')
            papers = cursor.fetchall()

            gaps = []
            for i in range(len(papers)):
                for j in range(i + 1, len(papers)):
                    p1_id, p1_title, p1_emb = papers[i]
                    p2_id, p2_title, p2_emb = papers[j]

                    if not p1_emb or not p2_emb:
                        continue

                    emb1 = np.frombuffer(p1_emb, dtype=np.float32)
                    emb2 = np.frombuffer(p2_emb, dtype=np.float32)

                    norm1, norm2 = np.linalg.norm(emb1), np.linalg.norm(emb2)
                    if norm1 == 0 or norm2 == 0:
                        continue

                    sim = float(np.dot(emb1, emb2) / (norm1 * norm2))

                    if sim > 0.7:
                        cursor.execute('''
                            SELECT 1 FROM citations
                            WHERE (source_paper_id = ? AND target_paper_id = ?)
                               OR (source_paper_id = ? AND target_paper_id = ?)
                        ''', (p1_id, p2_id, p2_id, p1_id))
                        if not cursor.fetchone():
                            gaps.append({
                                "paper_1": p1_title,
                                "paper_2": p2_title,
                                "similarity": round(sim, 4),
                                "status": "No Citation Link"
                            })
            return gaps[:10]

    def analyze_research_landscape(self, canon_limit: int = 5, frontier_limit: int = 5) -> Dict[str, Any]:
        """Run all analyses and return a complete landscape report."""
        return {
            "canon": self.identify_canon(canon_limit),
            "frontier": self.identify_frontier(frontier_limit),
            "conflicts": self.generate_conflict_report(),
            "gaps": self.perform_gap_analysis()
        }


# Global instance
analyzer = LandscapeAnalyzer()


def handle_analyze_research_landscape(args, **kwargs):
    try:
        report = analyzer.analyze_research_landscape(
            canon_limit=args.get("canon_limit", 5),
            frontier_limit=args.get("frontier_limit", 5)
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
        },
        "description": "Analyzes the academic knowledge graph: identifies Canon, Frontier, Conflicts, and Research Gaps.",
    },
    handler=handle_analyze_research_landscape,
    emoji="🗺️"
)
