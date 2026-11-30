import math

from study_agent.stages.merge import merge_evidence
from study_agent.state import Evidence, Plan, Source


def fake_embed(groups: dict[str, int]):
    """Claims in the same group get the same vector (similarity 1); different groups are
    orthogonal (similarity 0)."""
    size = max(groups.values(), default=0) + 1

    def embed(texts):
        return [[1.0 if i == groups[t] else 0.0 for i in range(size)] for t in texts]

    return embed


def ev(claim: str, source: str, section: str, quote: str | None = "q", page: int = 1):
    return Evidence(
        claim=claim,
        quote=quote,
        source=Source(kind="library", title=source, page=page),
        sections=[section],
        confidence="high" if quote else "low",
    )


PLAN = Plan(
    requirements=[],
    sections=[
        {"id": sid, "title": sid, "purpose": "p", "criteria": ["c"], "questions": ["q?"]}
        for sid in ("intro", "mechanisms", "evidence")
    ],
)


def test_duplicates_keep_the_best_item_and_every_section():
    items = [
        ev("Status is respect", "a.pdf", "evidence", quote=None),  # weaker duplicate
        ev("Status means being respected", "b.pdf", "intro"),  # verified quote: kept
        ev("Power is control of resources", "a.pdf", "mechanisms"),
    ]
    embed = fake_embed(
        {
            "Status is respect": 0,
            "Status means being respected": 0,
            "Power is control of resources": 1,
        }
    )
    merged, report = merge_evidence(items, PLAN, embed)
    assert report.before == 3 and report.after == 2
    status = next(e for e in merged if e.claim.startswith("Status"))
    assert status.source.title == "b.pdf" and status.quote == "q"
    assert set(status.sections) == {"intro", "evidence"}  # no section loses evidence


def test_threshold_decides_what_counts_as_a_duplicate():
    a, b = [1.0, 0.0], [math.cos(0.5), math.sin(0.5)]  # similarity ~0.88

    def embed(texts):
        return [a if t == "A" else b for t in texts]

    items = [ev("A", "x.pdf", "intro"), ev("B", "x.pdf", "intro")]
    assert merge_evidence(items, PLAN, embed, threshold=0.90)[1].after == 2
    assert merge_evidence(items, PLAN, embed, threshold=0.85)[1].after == 1


def test_items_are_numbered_from_1_in_outline_order():
    items = [
        ev("E", "a.pdf", "evidence"),
        ev("I", "a.pdf", "intro"),
        ev("M", "a.pdf", "mechanisms"),
    ]
    merged, _ = merge_evidence(items, PLAN, fake_embed({"E": 0, "I": 1, "M": 2}))
    assert [(e.id, e.claim) for e in merged] == [(1, "I"), (2, "M"), (3, "E")]


def test_gaps_and_source_spread_per_section():
    items = [ev(f"c{i}", "one.pdf", "intro") for i in range(5)] + [
        ev("m1", "one.pdf", "mechanisms"),
        ev("m2", "two.pdf", "mechanisms"),
    ]
    merged, report = merge_evidence(
        items, PLAN, fake_embed({e.claim: n for n, e in enumerate(items)})
    )
    assert report.gaps == ["evidence"]
    assert report.sources["intro"] == {"one.pdf": 5}
    assert report.sources["mechanisms"] == {"one.pdf": 1, "two.pdf": 1}
    assert report.one_sided == ["intro"]  # 5 of 5 from one source; mechanisms has too few


def test_no_evidence_means_every_section_is_a_gap():
    merged, report = merge_evidence([], PLAN, fake_embed({}))
    assert merged == [] and report.gaps == ["intro", "mechanisms", "evidence"]
