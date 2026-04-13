from __future__ import annotations

import logging
from typing import Any

from tools.academic_graph import graph_manager
from tools.config import db_path as configured_db_path
from tools.metadata_api import resolve_work
from tools.providers.models import ResolvedWork
from tools.metrics import precision_at_k, recall_at_k
from tools.recommendations import ResearchRecommender
from tools.registry import registry, tool_error, tool_result

logger = logging.getLogger(__name__)


def handle_resolve_paper(args: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    doi = args.get("doi")
    title = args.get("title")
    prefer = args.get("prefer", "openalex")
    try:
        work = resolve_work(doi=doi, title=title, prefer=str(prefer))
        if not work:
            return tool_result(success=False, error="Could not resolve metadata from Crossref/OpenAlex.")
        pid, action = graph_manager.upsert_from_resolved(
            work, source=args.get("source", "metadata_resolve")
        )
        return tool_result(
            success=True,
            paper_id=pid,
            action=action,
            metadata=work.model_dump(),
        )
    except Exception as e:
        logger.exception("resolve_paper")
        return tool_error(str(e))


def handle_recommend_papers(args: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    query = args.get("query") or ""
    mode = str(args.get("mode", "survey"))
    if mode not in ("survey", "gaps", "contradictions", "expand_seeds"):
        return tool_error(
            "mode must be one of: survey, gaps, contradictions, expand_seeds"
        )
    top_k = int(args.get("top_k", 10))
    seeds = args.get("seed_paper_ids") or []
    lambda_mmr = float(args.get("lambda_mmr", 0.75))
    if not query.strip():
        return tool_error("Provide a non-empty research query string.")
    if mode == "expand_seeds" and not seeds:
        return tool_error("expand_seeds mode requires seed_paper_ids.")
    try:
        rec = ResearchRecommender(configured_db_path())
        rows = rec.recommend(
            graph_manager.model,
            query=query,
            mode=mode,
            top_k=top_k,
            seed_paper_ids=[int(x) for x in seeds],
            lambda_mmr=lambda_mmr,
        )
        return tool_result(success=True, recommendations=rows, mode=mode)
    except Exception as e:
        logger.exception("recommend_papers")
        return tool_error(str(e))


def handle_evaluate_recommendations(args: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    ranked = args.get("recommended_paper_ids") or []
    gold = set(args.get("relevant_paper_ids") or [])
    k = int(args.get("k", 10))
    try:
        ids = [int(x) for x in ranked]
        p = precision_at_k(ids, gold, k)
        r = recall_at_k(ids, gold, k)
        return tool_result(
            success=True,
            precision_at_k=p,
            recall_at_k=r,
            k=k,
        )
    except Exception as e:
        return tool_error(str(e))


registry.register(
    name="resolve_paper_metadata",
    toolset="academic_engine",
    schema={
        "type": "object",
        "properties": {
            "doi": {"type": "string", "description": "DOI (preferred when known)"},
            "title": {"type": "string", "description": "Title search when DOI unknown"},
            "prefer": {
                "type": "string",
                "enum": ["openalex", "crossref"],
                "default": "openalex",
            },
            "source": {"type": "string", "description": "Provenance label stored on insert"},
        },
        "description": "Resolves authoritative metadata via OpenAlex/Crossref and upserts a deduplicated paper row with a research embedding.",
    },
    handler=handle_resolve_paper,
    emoji="📚",
)

registry.register(
    name="recommend_papers",
    toolset="academic_engine",
    schema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Research question or topic description"},
            "mode": {
                "type": "string",
                "enum": ["survey", "gaps", "contradictions", "expand_seeds"],
                "default": "survey",
            },
            "top_k": {"type": "integer", "default": 10},
            "seed_paper_ids": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "For expand_seeds mode: anchor papers",
            },
            "lambda_mmr": {
                "type": "number",
                "default": 0.75,
                "description": "MMR balance: higher favors relevance vs diversity",
            },
        },
        "required": ["query"],
        "description": "Ranked, explainable paper suggestions combining semantic alignment, graph centrality, and recency; optional MMR diversification.",
    },
    handler=handle_recommend_papers,
    emoji="🎯",
)

registry.register(
    name="evaluate_recommendation_ranking",
    toolset="academic_engine",
    schema={
        "type": "object",
        "properties": {
            "recommended_paper_ids": {
                "type": "array",
                "items": {"type": "integer"},
            },
            "relevant_paper_ids": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Ground-truth relevant ids for offline evaluation",
            },
            "k": {"type": "integer", "default": 10},
        },
        "required": ["recommended_paper_ids", "relevant_paper_ids"],
        "description": "Computes precision/recall at k for a ranked list against a labeled relevant set.",
    },
    handler=handle_evaluate_recommendations,
    emoji="📐",
)
