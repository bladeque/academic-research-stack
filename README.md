# Academic Research Stack (ARL-S)

This repository contains the core implementation of the Agentic Research Loop - Synthesis (ARL-S) system.

## Core Components
- `tools/academic_graph.py`: Manages the SQLite-backed citation graph and semantic embeddings.
- `tools/expansion_loop.py`: Implements the recursive BFS expansion of the research graph.
- `tools/resource_downloader.py`: Tiered PDF acquisition system.
- `tools/pdf_analyzer.py`: Citation extraction and intent classification.
- `tools/landscape_analyzer.py`: Identifies The Canon, The Frontier, and Research Gaps.

## Technical Stack
- **Embeddings**: all-MiniLM-L6-v2 (SentenceTransformers)
- **Database**: SQLite3 (storing vectors as BLOBs)
- **PDF Processing**: PyMuPDF