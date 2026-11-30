"""Evidence merge: one clean, numbered list of evidence mapped to the outline.

- **Duplicates:** the same claim often comes back for several questions or sections. Claims
  are compared by embedding (the library's own model, local, no LLM call); above the
  threshold they are one claim. The better one is kept (a verified quote beats none) and it
  inherits every section the duplicates supported, so no section loses evidence.
- **Numbers:** items are numbered from 1, so later stages can refer to "evidence 12".
- **Gaps:** sections left with no evidence are reported, not hidden.
- **Source spread:** claims per source, per section. A section that leans on one source is
  flagged, so a lopsided report is visible before it's written.
"""

from collections import Counter
from collections.abc import Callable

from study_agent.state import Evidence, MergeReport, Plan

# texts -> unit-length vectors (so a dot product is the cosine similarity)
Embed = Callable[[list[str]], list[list[float]]]

CONFIDENCE = {"high": 2, "medium": 1, "low": 0}


def _quality(e: Evidence) -> tuple[int, int]:
    return (e.quote is not None, CONFIDENCE[e.confidence])


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def merge_evidence(
    evidence: list[Evidence],
    plan: Plan,
    embed: Embed,
    threshold: float = 0.90,
    dominant_share: float = 0.7,
) -> tuple[list[Evidence], MergeReport]:
    """`dominant_share`: a section with at least 5 claims, more than this share of them from
    one source, is flagged as one-sided."""
    vectors = embed([e.claim for e in evidence]) if evidence else []

    # Best first, so the item kept in each group of duplicates is the strongest one.
    order = sorted(range(len(evidence)), key=lambda i: _quality(evidence[i]), reverse=True)
    kept: list[int] = []
    sections: dict[int, list[str]] = {}
    for i in order:
        twin = next((k for k in kept if _dot(vectors[i], vectors[k]) >= threshold), None)
        if twin is None:
            kept.append(i)
            sections[i] = list(evidence[i].sections)
        else:
            sections[twin] += [s for s in evidence[i].sections if s not in sections[twin]]

    # Number in outline order, then original order, so evidence for a section sits together.
    position = {s.id: n for n, s in enumerate(plan.sections)}
    kept.sort(key=lambda i: (min(position.get(s, len(position)) for s in sections[i]), i))
    merged = [
        evidence[i].model_copy(update={"id": n, "sections": sections[i]})
        for n, i in enumerate(kept, 1)
    ]

    spread = {
        s.id: dict(Counter(e.source.title for e in merged if s.id in e.sections).most_common())
        for s in plan.sections
    }
    one_sided = [
        sid
        for sid, counts in spread.items()
        if (total := sum(counts.values())) >= 5 and max(counts.values()) / total > dominant_share
    ]
    report = MergeReport(
        before=len(evidence),
        after=len(merged),
        gaps=[sid for sid, counts in spread.items() if not counts],
        sources=spread,
        one_sided=one_sided,
    )
    return merged, report
