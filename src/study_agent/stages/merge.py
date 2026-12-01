"""Evidence merge: one clean, numbered list of evidence mapped to the outline.

- **Duplicates:** the same claim often comes back for several questions, sections or
  sources. Claims are compared by embedding (the library's own model, local, no LLM call);
  above the threshold they are one claim. The stronger one is kept and it inherits every
  section the duplicates supported, so no section loses evidence. Stronger means: a verified
  quote, then my own library (course material), then the evidence level (a meta-analysis
  beats a single trial), then papers over websites.
- **Conflicts:** related claims from different sources that contradict each other are
  flagged on both items, so the writer discusses the disagreement instead of picking a side.
  Embeddings can't tell agreement from disagreement ("X improves memory" and "X doesn't
  improve memory" are close), so they only pick the candidate pairs: related but not
  duplicates. A model decides which ones contradict, one call per section.
- **Numbers:** items are numbered from 1, so later stages can refer to "evidence 12".
- **Gaps:** sections left with no evidence are reported, not hidden.
- **Source spread:** claims per source, per section. A section that leans on one source is
  flagged, so a lopsided report is visible before it's written.
"""

from collections import Counter
from collections.abc import Callable
from typing import get_args

from pydantic import Field

from study_agent.llm import LLM
from study_agent.prompts import load_prompt
from study_agent.state import Conflict, Evidence, EvidenceLevel, MergeReport, Model, Plan

# texts -> unit-length vectors (so a dot product is the cosine similarity)
Embed = Callable[[list[str]], list[list[float]]]

CONFIDENCE = {"high": 2, "medium": 1, "low": 0}
# EvidenceLevel lists the strongest first. No level ranks below every level.
LEVEL = {level: n for n, level in enumerate(reversed(get_args(EvidenceLevel)), 1)}
KIND = {"library": 4, "paper": 3, "arxiv": 2, "web": 1, "wikipedia": 0}


def strength(e: Evidence) -> tuple[bool, int, int]:
    """How much a source counts: my course material, then evidence level, then kind."""
    return (e.source.kind == "library", LEVEL.get(e.evidence_level, 0), KIND[e.source.kind])


def _quality(e: Evidence) -> tuple[bool, tuple[bool, int, int], int]:
    # A verified quote first: a claim that can't be checked shouldn't replace one that can.
    return (e.quote is not None, strength(e), CONFIDENCE[e.confidence])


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
    stronger_kept = 0
    for i in order:
        twin = next((k for k in kept if _dot(vectors[i], vectors[k]) >= threshold), None)
        if twin is None:
            kept.append(i)
            sections[i] = list(evidence[i].sections)
        else:
            sections[twin] += [s for s in evidence[i].sections if s not in sections[twin]]
            stronger_kept += evidence[i].source.title != evidence[twin].source.title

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
        stronger_kept=stronger_kept,
    )
    return merged, report


# --- Conflicts -------------------------------------------------------------------------------


class Verdict(Model):
    pair: int = Field(ge=1)
    note: str = Field(min_length=1)


class Contradictions(Model):
    conflicts: list[Verdict] = []


def find_conflicts(
    evidence: list[Evidence],
    plan: Plan,
    embed: Embed,
    llm: LLM,
    threshold: float = 0.90,
    related: float = 0.75,
    max_pairs: int = 12,
) -> tuple[list[Evidence], int]:
    """Flag contradicting items from different sources. Candidates per section are pairs
    with a similarity between `related` and the duplicate `threshold`, most similar first,
    at most `max_pairs`. Returns the evidence with `conflicts` set, and the pair count."""
    if len(evidence) < 2:
        return evidence, 0
    vectors = dict(zip((e.id for e in evidence), embed([e.claim for e in evidence]), strict=True))
    found: dict[tuple[int, int], str] = {}
    for section in plan.sections:
        items = [e for e in evidence if section.id in e.sections]
        candidates = sorted(
            (
                (sim, a, b)
                for n, a in enumerate(items)
                for b in items[n + 1 :]
                if a.source.title != b.source.title
                and (a.id, b.id) not in found
                and related <= (sim := _dot(vectors[a.id], vectors[b.id])) < threshold
            ),
            key=lambda c: c[0],
            reverse=True,
        )[:max_pairs]
        if not candidates:
            continue
        pairs = "\n\n".join(
            f"P{n}:\n  A: {_describe(a)}\n  B: {_describe(b)}"
            for n, (_, a, b) in enumerate(candidates, 1)
        )
        messages = load_prompt(
            "conflicts", section=f"{section.title}: {section.purpose}", pairs=pairs
        )
        for v in llm.complete("evaluator", messages, Contradictions).conflicts:
            if v.pair <= len(candidates):
                _, a, b = candidates[v.pair - 1]
                found[(a.id, b.id)] = v.note

    def conflicts(e: Evidence) -> list[Conflict]:
        return [
            Conflict(with_id=b if a == e.id else a, note=note)
            for (a, b), note in found.items()
            if e.id in (a, b)
        ]

    return [e.model_copy(update={"conflicts": conflicts(e)}) for e in evidence], len(found)


def _describe(e: Evidence) -> str:
    level = f", {e.evidence_level}" if e.evidence_level else ""
    quote = f' Quote: "{e.quote}"' if e.quote else ""
    return f"{e.claim} ({e.source.citation()}{level}).{quote}"
