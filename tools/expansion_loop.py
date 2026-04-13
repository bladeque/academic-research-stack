from __future__ import annotations

import logging
import os
import time
from typing import Any

from tools.academic_graph import graph_manager
from tools.bibliography import extract_structured_references
from tools.config import downloads_dir
from tools.metadata_api import resolve_work
from tools.pdf_analyzer import classify_citation_intent, extract_citations_from_pdf
from tools.registry import registry, tool_error, tool_result
from tools.resource_downloader import download_resource

logger = logging.getLogger(__name__)


def _ingest_structured_references(paper_id: int, pdf_path: str) -> int:
    refs = extract_structured_references(pdf_path)
    n = 0
    for ref in refs:
        doi = ref.get("doi")
        raw = ref.get("raw_text") or ""
        title_hint = ref.get("title_hint")
        work = None
        if doi:
            work = resolve_work(doi=doi)
        elif title_hint and len(str(title_hint).strip()) >= 14:
            work = resolve_work(title=str(title_hint).strip())
        elif len(raw) >= 24:
            work = resolve_work(title=raw[:280].strip())
        if not work:
            continue
        tid, _ = graph_manager.upsert_from_resolved(
            work, source=f"bib_struct_{paper_id}"
        )
        intent = classify_citation_intent(raw[:500])
        graph_manager.add_citation(
            source_id=paper_id,
            target_id=tid,
            citation_type=intent,
            context_snippet=raw[:800],
        )
        n += 1
    return n


def _ingest_heuristic_citations(paper_id: int, file_path: str) -> int:
    citations = extract_citations_from_pdf(file_path)
    n = 0
    for cit in citations:
        target_title = cit["citation"]
        target_id = graph_manager.add_paper(
            title=target_title,
            source=f"citation_from_{paper_id}",
        )
        intent = classify_citation_intent(cit["context"])
        graph_manager.add_citation(
            source_id=paper_id,
            target_id=target_id,
            citation_type=intent,
            context_snippet=cit["context"],
        )
        n += 1
    return n


def expansion_loop_logic(
    max_depth: int = 3,
    batch_size: int = 5,
    max_pdf_budget: int = 25,
    use_structured_references: bool = True,
) -> dict[str, Any]:
    current_depth = 0
    processed_papers: set[int] = set()
    pdf_ops = 0

    while current_depth < max_depth:
        logger.info("Expansion depth %s/%s", current_depth + 1, max_depth)

        frontier = graph_manager.get_frontier(limit=batch_size)
        if not frontier:
            logger.info("Frontier empty; stopping.")
            break

        papers_to_process = [p for p in frontier if p["id"] not in processed_papers]
        if not papers_to_process:
            logger.info("No new frontier papers; stopping.")
            break

        budget_stop = False
        for paper in papers_to_process:
            if pdf_ops >= max_pdf_budget:
                logger.info("PDF budget exhausted (%s).", max_pdf_budget)
                budget_stop = True
                break

            paper_id = int(paper["id"])
            doi = paper.get("doi")
            file_path = paper.get("file_path")

            if doi and graph_manager.should_skip_expansion(str(doi)):
                logger.warning("Skipping DOI %s after repeated failures.", doi)
                processed_papers.add(paper_id)
                continue

            if not file_path or not os.path.exists(file_path):
                if not doi:
                    logger.warning("Paper %s has no DOI; cannot fetch PDF.", paper_id)
                    processed_papers.add(paper_id)
                    continue

                dl_root = downloads_dir()
                dl_root.mkdir(parents=True, exist_ok=True)
                dest_path = str(dl_root / f"{str(doi).replace('/', '_')}.pdf")

                dl_res = download_resource(str(doi), dest_path)
                if isinstance(dl_res, dict) and dl_res.get("success"):
                    file_path = dest_path
                else:
                    err = (
                        dl_res.get("error", dl_res)
                        if isinstance(dl_res, dict)
                        else str(dl_res)
                    )
                    graph_manager.record_expansion_failure(
                        str(doi), f"download_failed:{err}"
                    )
                    logger.error("Download failed for %s: %s", doi, err)
                    processed_papers.add(paper_id)
                    continue

            pdf_ops += 1
            try:
                if use_structured_references:
                    n_struct = _ingest_structured_references(paper_id, file_path)
                    logger.info(
                        "Structured references ingested: %s (paper %s)",
                        n_struct,
                        paper_id,
                    )
                    if n_struct == 0:
                        n_heur = _ingest_heuristic_citations(paper_id, file_path)
                        logger.info(
                            "Fallback in-text citations: %s (paper %s)",
                            n_heur,
                            paper_id,
                        )
                else:
                    _ingest_heuristic_citations(paper_id, file_path)

                processed_papers.add(paper_id)
            except Exception as e:
                logger.exception("Citation processing failed for paper %s", paper_id)
                if doi:
                    graph_manager.record_expansion_failure(str(doi), f"parse:{e!s}")
                processed_papers.add(paper_id)

        if budget_stop:
            break

        current_depth += 1
        time.sleep(0.5)

    return tool_result(
        success=True,
        depth_reached=current_depth,
        total_processed=len(processed_papers),
        pdf_operations=pdf_ops,
    )


def academic_engine_expand_graph(
    max_depth: int = 3,
    batch_size: int = 5,
    max_pdf_budget: int = 25,
    use_structured_references: bool = True,
) -> dict[str, Any]:
    return expansion_loop_logic(
        max_depth=max_depth,
        batch_size=batch_size,
        max_pdf_budget=max_pdf_budget,
        use_structured_references=use_structured_references,
    )


def handle_recursive_expansion(args: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    max_depth = int(args.get("max_depth", 3))
    batch_size = int(args.get("batch_size", 5))
    max_pdf_budget = int(args.get("max_pdf_budget", 25))
    use_structured = bool(args.get("use_structured_references", True))
    try:
        return academic_engine_expand_graph(
            max_depth=max_depth,
            batch_size=batch_size,
            max_pdf_budget=max_pdf_budget,
            use_structured_references=use_structured,
        )
    except Exception as e:
        return tool_error(str(e))


registry.register(
    name="academic_engine_expand_graph",
    toolset="academic_engine",
    schema={
        "type": "object",
        "properties": {
            "max_depth": {"type": "integer", "default": 3},
            "batch_size": {"type": "integer", "default": 5},
            "max_pdf_budget": {
                "type": "integer",
                "default": 25,
                "description": "Cap PDF opens (each counts toward API/network budget)",
            },
            "use_structured_references": {
                "type": "boolean",
                "default": True,
                "description": "Prefer bibliography/DOI resolution; fall back to in-text heuristics",
            },
        },
        "description": "Budgeted graph expansion: resolves references via Crossref/OpenAlex when possible, tracks download failures, and falls back to in-text citation heuristics.",
    },
    handler=handle_recursive_expansion,
    emoji="🌀",
)
