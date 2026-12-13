from butter.analyze import (
    analyze_answer,
    classify_domain,
    extract_citations,
    find_entities,
    sentiment_for,
)
from butter.models import BrandProject, Competitor


def _project() -> BrandProject:
    return BrandProject(
        id="acme", name="Acme", aliases=["Acme Inc"],
        domains=["acme.com"], website="https://acme.com",
        competitors=[Competitor(name="Globex", domains=["globex.com"])],
    )


def test_finds_brand_and_competitor():
    text = "Acme is a strong option. Globex is also frequently recommended."
    mentions = find_entities(text, _project())
    names = {m["entity"]: m for m in mentions}
    assert "Acme" in names and names["Acme"]["is_brand"] is True
    assert "Globex" in names and names["Globex"]["is_brand"] is False
    # every mention carries a 1-based position (rank among companies named)
    assert all(isinstance(m["position"], int) and m["position"] >= 1 for m in mentions)
    assert names["Acme"]["position"] == 1  # Acme appears first


def test_alias_does_not_count_as_a_second_company():
    """A company's alias must not add a second rank slot to brand position."""
    p = BrandProject(
        id="acme", name="Acme", aliases=["Acme CRM"],
        competitors=[Competitor(name="Globex", aliases=["Globex Corp"])],
    )
    text = "Globex Corp is named first. Acme CRM is a strong choice."
    mentions = find_entities(text, p)
    assert [m["entity"] for m in mentions] == ["Globex", "Acme"]
    assert [m["position"] for m in mentions] == [1, 2]
    assert mentions[0]["count"] == 1 and mentions[1]["count"] == 1
    assert analyze_answer(text, [], p).brand_position == 2


def test_repeated_mentions_of_one_company_are_counted():
    p = BrandProject(id="acme", name="Acme", aliases=["Acme CRM"],
                     competitors=[Competitor(name="Globex")])
    mentions = find_entities("Acme CRM leads. Later, Acme is mentioned again.", p)
    assert len(mentions) == 1
    assert mentions[0]["entity"] == "Acme"
    assert mentions[0]["count"] == 2


def test_sentiment_heuristic():
    assert sentiment_for("Acme is the best and most reliable tool", 0) == "positive"
    assert sentiment_for("Acme is slow and unreliable", 0) == "negative"
    assert sentiment_for("Acme is a company", 0) == "neutral"


def test_domain_classification():
    p = _project()
    assert classify_domain("acme.com", p) == "own"
    assert classify_domain("globex.com", p) == "competitor"
    assert classify_domain("reddit.com", p) == "social"
    assert classify_domain("g2.com", p) == "review"
    assert classify_domain("wikipedia.org", p) == "institutional"
    assert classify_domain("random-blog.io", p) == "other"


def test_extract_citations_dedupes_and_classifies():
    p = _project()
    cits = extract_citations("see https://acme.com and https://acme.com", [], p)
    assert len(cits) == 1
    assert cits[0]["domain"] == "acme.com" and cits[0]["category"] == "own"


def test_analyze_answer_end_to_end():
    p = _project()
    result = analyze_answer("Acme leads the pack. Globex follows.", ["https://acme.com"], p)
    assert result.brand_mentioned is True
    assert result.brand_position == 1
    assert result.brand_sentiment in ("positive", "neutral", "negative")
    assert any(c["is_brand"] for c in result.citations)
