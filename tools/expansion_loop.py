import logging
import asyncio
import os
from typing import List, Dict, Any
from tools.registry import registry, tool_result, tool_error
from tools.academic_graph import graph_manager
from tools.resource_downloader import download_resource
from tools.pdf_analyzer import extract_citations_from_pdf, classify_citation_intent

logger = logging.getLogger(__name__)

async def expansion_loop_logic(max_depth: int = 3, batch_size: int = 5):
    """
    Recursive loop to expand the academic graph.
    1. Fetch frontier papers.
    2. Download PDFs.
    3. Extract citations.
    4. Update graph.
    """
    current_depth = 0
    processed_papers = set()

    while current_depth < max_depth:
        logger.info(f"Starting expansion loop depth {current_depth + 1}/{max_depth}")

        # 1. Fetch frontier
        frontier = graph_manager.get_frontier(limit=batch_size)
        if not frontier:
            logger.info("Frontier is empty. Terminating loop.")
            break

        papers_to_process = [p for p in frontier if p['id'] not in processed_papers]
        if not papers_to_process:
            logger.info("No new papers to process in current frontier. Terminating.")
            break

        for paper in papers_to_process:
            paper_id = paper['id']
            doi = paper.get('doi')
            file_path = paper.get('file_path')

            # 2. Download PDF if not already present
            if not file_path or not os.path.exists(file_path):
                if not doi:
                    logger.warning(f"Paper {paper_id} has no DOI, skipping download.")
                    processed_papers.add(paper_id)
                    continue

                # Construct a destination path based on DOI
                os.makedirs("/home/ubuntu/.hermes/hermes-agent/downloads", exist_ok=True)
                dest_path = f"/home/ubuntu/.hermes/hermes-agent/downloads/{doi.replace('/', '_')}.pdf"

                dl_res = download_resource(doi, dest_path)
                if isinstance(dl_res, dict) and dl_res.get('success'):
                    file_path = dest_path
                else:
                    logger.error(f"Failed to download {doi}: {dl_res}")
                    processed_papers.add(paper_id)
                    continue

            # 3. Analyze Citations
            try:
                citations = extract_citations_from_pdf(file_path)
                logger.info(f"Found {len(citations)} citations in paper {paper_id}")

                # 4. Update Graph with each discovered citation
                for cit in citations:
                    target_title = cit['citation']
                    target_id = graph_manager.add_paper(
                        title=target_title,
                        source=f"citation_from_{paper_id}"
                    )

                    # Classify the intent of the citation
                    intent = classify_citation_intent(cit['context'])

                    graph_manager.add_citation(
                        source_id=paper_id,
                        target_id=target_id,
                        citation_type=intent,
                        context_snippet=cit['context']
                    )

                processed_papers.add(paper_id)
            except Exception as e:
                logger.error(f"Error processing citations for paper {paper_id}: {e}")
                processed_papers.add(paper_id)

        current_depth += 1
        # Small sleep to avoid hammering APIs
        await asyncio.sleep(0.5)

    return tool_result(success=True, depth_reached=current_depth, total_processed=len(processed_papers))


def academic_engine_expand_graph(max_depth: int = 3, batch_size: int = 5) -> dict:
    """Synchronous wrapper for the async expansion loop."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    result = loop.run_until_complete(expansion_loop_logic(max_depth, batch_size))
    loop.close()
    return result


def handle_recursive_expansion(args, **kwargs):
    max_depth = args.get("max_depth", 3)
    batch_size = args.get("batch_size", 5)
    try:
        return academic_engine_expand_graph(max_depth, batch_size)
    except Exception as e:
        return tool_error(str(e))


# Tool Registry
registry.register(
    name="academic_engine_expand_graph",
    toolset="academic_engine",
    schema={
        "type": "object",
        "properties": {
            "max_depth": {"type": "integer", "default": 3},
            "batch_size": {"type": "integer", "default": 5},
        },
        "description": "Runs the recursive PDF analysis and graph expansion loop.",
    },
    handler=handle_recursive_expansion,
    emoji="🌀"
)
