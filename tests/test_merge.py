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


# --- Cross-source -----------------------------------------------------------------------------


def web(claim, title, level=None, kind="paper", section="evidence", quote="q"):
    return Evidence(
        claim=claim,
        quote=quote,
        source=Source(kind=kind, title=title, url=f"https://x/{title}"),
        evidence_level=level,
        sections=[section],
        confidence="high" if quote else "low",
    )


def test_the_stronger_source_is_kept_for_the_same_claim():
    trial = web("Creatine helps memory", "Trial", level="rct")
    meta = web("Creatine improves memory", "Meta", level="meta-analysis")
    blog = web("Creatine boosts memory", "Blog", kind="web")
    embed = fake_embed({c.claim: 0 for c in (trial, meta, blog)})
    (kept,), report = merge_evidence([blog, trial, meta], PLAN, embed)
    assert kept.source.title == "Meta"
    assert report.stronger_kept == 2

    # My library outranks any level; a verified quote outranks the library.
    notes = ev("Creatine aids memory", "lecture.pdf", "evidence")
    embed = fake_embed({"Creatine improves memory": 0, "Creatine aids memory": 0})
    (kept,), _ = merge_evidence([meta, notes], PLAN, embed)
    assert kept.source.title == "lecture.pdf"
    unquoted = ev("Creatine aids memory", "lecture.pdf", "evidence", quote=None)
    (kept,), _ = merge_evidence([meta, unquoted], PLAN, embed)
    assert kept.source.title == "Meta"


def angle_embed(angles: dict[str, float]):
    """Unit vectors at given angles: similarity = cos(difference)."""
    return lambda texts: [[math.cos(angles[t]), math.sin(angles[t])] for t in texts]


def test_contradictions_between_sources_are_flagged_on_both_items():
    from study_agent.llm import FakeLLM
    from study_agent.stages.merge import find_conflicts

    items = [
        web("Creatine improves memory", "Trial", level="rct").model_copy(update={"id": 1}),
        web("Creatine has no effect on memory", "Meta", level="meta-analysis").model_copy(
            update={"id": 2}
        ),
        web("Creatine is safe", "Review").model_copy(update={"id": 3}),
        web("Creatine improves recall", "Trial").model_copy(update={"id": 4}),  # same source
    ]
    embed = angle_embed(
        {
            "Creatine improves memory": 0.0,
            "Creatine has no effect on memory": 0.5,  # cos 0.88: related, not a duplicate
            "Creatine is safe": 1.5,  # unrelated
            "Creatine improves recall": 0.3,  # related to 1, but the same source
        }
    )
    llm = FakeLLM(
        {
            "evaluator": [
                {
                    "conflicts": [
                        {"pair": 1, "note": "A trial finds a gain; a meta-analysis finds none."}
                    ]
                }
            ]
        }
    )
    flagged, count = find_conflicts(items, PLAN, embed, llm)
    assert count == 1
    (call,) = llm.calls
    prompt = call.messages[-1]["content"]
    # Only 1-2: 1-4 share a source, 2-4 are near-duplicates (cos 0.98), 3 is unrelated.
    assert "P1:" in prompt and "P2:" not in prompt
    assert "(Meta, meta-analysis)" in prompt
    one, two, three, four = flagged
    assert [c.with_id for c in one.conflicts] == [2]
    assert [c.with_id for c in two.conflicts] == [1]
    assert two.conflicts[0].note.startswith("A trial finds a gain")
    assert three.conflicts == four.conflicts == []


def test_no_candidates_no_model_call():
    from study_agent.llm import FakeLLM
    from study_agent.stages.merge import find_conflicts

    items = [web("a", "A").model_copy(update={"id": 1}), web("b", "B").model_copy(update={"id": 2})]
    flagged, count = find_conflicts(items, PLAN, angle_embed({"a": 0.0, "b": 1.5}), FakeLLM({}))
    assert count == 0 and flagged == items
