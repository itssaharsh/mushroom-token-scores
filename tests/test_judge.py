"""T5 judge helper tests — no API calls."""

from src.baselines.judge import PROMPT_VARIANTS, locate_quotes


def test_locate_simple_quote():
    spans, fails = locate_quotes(["world"], "hello world")
    assert spans == [(6, 11)] and fails == 0


def test_locate_failure_counted_not_dropped():
    spans, fails = locate_quotes(["xyz", "hello"], "hello world")
    assert spans == [(0, 5)]
    assert fails == 1


def test_locate_repeated_quote_advances():
    spans, fails = locate_quotes(["ab", "ab"], "ab cd ab")
    assert spans == [(0, 2), (6, 8)] and fails == 0


def test_locate_unicode_exact():
    text = "قال إن 摩云蛛属 وُصف عام 1880"
    spans, fails = locate_quotes(["摩云蛛属", "1880"], text)
    assert fails == 0
    for (s, e), q in zip(spans, ["摩云蛛属", "1880"], strict=True):
        assert text[s:e] == q


def test_prompt_variants_format():
    for name, tpl in PROMPT_VARIANTS.items():
        p = tpl.format(question="Q?", reference="REF", answer="A", lang="EN",
                       wiki_url="https://en.wikipedia.org/wiki/X")
        assert "REF" in p and "A" in p, name
