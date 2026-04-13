# Academic Research Stack (ARL-S)

This repository contains the core implementation of the Agentic Research Loop - Synthesis (ARL-S) system.

## Core Components
- `tools/academic_graph.py`: SQLite citation graph, semantic embeddings, DOI/OpenAlex deduplication, expansion failure tracking.
- `tools/expansion_loop.py`: Budgeted expansion with bibliography-first ingestion (Crossref/OpenAlex resolution) and in-text fallback.
- `tools/metadata_api.py`: Polite OpenAlex / Crossref clients (httpx + retries) for authoritative metadata.
- `tools/bibliography.py`: Reference-section extraction and DOI parsing from PDFs.
- `tools/gap_analysis.py`: FAISS-backed semantic gap detection (similar papers without edges).
- `tools/recommendations.py`: Query- and mode-aware ranking with MMR diversification and human-readable reasons.
- `tools/resource_downloader.py`: Direct URL or DOI resolution via Unpaywall.
- `tools/pdf_analyzer.py`: In-text citation heuristics and/or structured references.
- `tools/landscape_analyzer.py`: Canon, frontier, conflicts, and configurable semantic gaps.

## Technical Stack
- **Embeddings**: all-MiniLM-L6-v2 (SentenceTransformers)
- **Database**: SQLite3 (vectors as BLOBs; optional OpenAlex id + normalized titles for identity)
- **PDF Processing**: PyMuPDF
- **Similarity search**: FAISS (inner product on L2-normalized embeddings ≈ cosine)
- **Metadata**: OpenAlex + Crossref (set `ACADEMIC_STACK_OPENALEX_MAILTO` for polite pool access)

## Agent integration
- Import the package so all tools self-register: `import tools` (from the repo root or after `pip install -e .`).
- Use `tools.registry.invoke("tool_name", {"arg": ...})` to run a handler, or `tools.registry.openai_tools()` for OpenAI-style `tools=[...]` payloads.
- Key discovery tools: `resolve_paper_metadata` (authoritative metadata + deduped upsert), `recommend_papers` (survey / gaps / contradictions / expand_seeds), `evaluate_recommendation_ranking` (precision/recall@k).
- **Provider hooks (MCP-friendly):** import `tools.providers` and call `set_metadata_resolver(...)` / `set_fulltext_source(...)` with implementations that wrap your MCP tools (see `CallbackMetadataResolver` / `CallbackFulltextSource`). Defaults use in-process OpenAlex/Crossref + httpx. Environment: `ACADEMIC_STACK_METADATA_CHAIN=openalex,crossref` (order for built-in providers) and `ACADEMIC_STACK_FULLTEXT_CHAIN=direct,unpaywall` (try direct URL then Unpaywall for DOIs).
- Data directory defaults to `~/.academic_research_stack/` (SQLite DB and PDF downloads). Override with `ACADEMIC_STACK_DATA_DIR`.
- Unpaywall requests use `ACADEMIC_STACK_UNPAYWALL_EMAIL` (polite API use); defaults to `you@example.com` if unset.

## Install
```bash
pip install -e ".[dev]"   # editable install + pytest
pytest
```
Full install pulls **sentence-transformers** (and typically PyTorch); first-time setup can take several minutes.