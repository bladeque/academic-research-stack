from tools.identity import normalize_title, title_year_fuzzy_match


def test_normalize_title_strips_noise() -> None:
    assert normalize_title("  Neural   Networks: A Survey!  ") == "neural networks a survey"


def test_fuzzy_year_gate() -> None:
    assert not title_year_fuzzy_match("foo bar", "foo bar", 2020, 1990)
    assert title_year_fuzzy_match(
        "Attention Is All You Need",
        "Attention is All You Need",
        2017,
        2017,
    )
