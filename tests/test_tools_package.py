from __future__ import annotations


def test_import_tools_registers_expected_tool_count(isolated_data_dir: None) -> None:
    import tools

    names = {t.name for t in tools.registry.all_specs()}
    assert names == {
        "academic_graph_add_paper",
        "academic_graph_add_citation",
        "academic_graph_get_frontier",
        "download_academic_resource",
        "analyze_pdf_citations",
        "academic_engine_expand_graph",
        "analyze_research_landscape",
        "resolve_paper_metadata",
        "recommend_papers",
        "evaluate_recommendation_ranking",
    }
