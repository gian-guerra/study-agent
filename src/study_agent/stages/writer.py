"""The writer: one cited report from the outline and the numbered evidence.

It writes one section at a time, each from only that section's evidence. That keeps each
prompt small enough for a local model, makes every citation checkable against exactly what
the section was given, and lets the evaluator loop (PER-33) rewrite only the sections that
need fixes.

Citations are checked in code: a citation to evidence the section wasn't given gets one
fix; if it survives that, it is removed from the text and recorded. The reference list is
built from the evidence, never written by the model.
"""

import re

from pydantic import Field

from study_agent.llm import LLM
from study_agent.prompts import load_prompt
from study_agent.state import Brief, Criterion, Draft, DraftSection, Evidence, Model, Plan, Section

CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


class SectionText(Model):
    text: str = Field(min_length=1)


def citations(text: str) -> list[int]:
    """Evidence ids cited as [3], [3][7] or [3, 7], in order of first appearance."""
    found: list[int] = []
    for group in CITATION.findall(text):
        for n in re.split(r"[,;]", group):
            if int(n) not in found:
                found.append(int(n))
    return found


def strip_citations(text: str, ids: set[int]) -> str:
    """Remove citations to `ids`, keeping any other ids in the same brackets."""

    def replace(match: re.Match) -> str:
        kept = [n for n in re.split(r"\s*[,;]\s*", match[1]) if int(n) not in ids]
        return f"[{', '.join(kept)}]" if kept else ""

    text = CITATION.sub(replace, text)
    return re.sub(r" +([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", text))


def _evidence_lines(items: list[Evidence]) -> str:
    lines = []
    for e in items:
        quote = f' Quote: "{e.quote}"' if e.quote else " (unverified quote)"
        level = f" [{e.evidence_level}]" if e.evidence_level else ""
        lines.append(f"[{e.id}] {e.claim} ({e.source.citation()}){level}.{quote}")
        lines += [f"    Conflicts with [{c.with_id}]: {c.note}" for c in e.conflicts]
    return "\n".join(lines)


def _criteria_lines(section: Section, rubric: list[Criterion]) -> str:
    lines = []
    for c in rubric:
        if c.id in section.criteria:
            excellent = c.levels.get("Excellent")
            lines.append(
                f"- {c.name}: {c.description}" + (f" Excellent: {excellent}" if excellent else "")
            )
    return "\n".join(lines) or "(none)"


def write_section(
    brief: Brief,
    plan: Plan,
    rubric: list[Criterion],
    section: Section,
    evidence: list[Evidence],
    llm: LLM,
    previous: str | None = None,
    fixes: list[str] | None = None,
) -> DraftSection:
    """Write (or, with `previous` and `fixes`, revise) one section."""
    items = [e for e in evidence if section.id in e.sections]
    if not items:
        return DraftSection(
            id=section.id,
            title=section.title,
            text=f"[GAP: no evidence was found for this section. It should: {section.purpose}]",
            gap=True,
        )

    revision = ""
    if previous is not None:
        revision = (
            "\nRevise this existing version of the section. Apply these fixes and keep "
            "everything else that is correct:\n"
            + "\n".join(f"- {f}" for f in fixes or [])
            + f"\n\nExisting version:\n{previous}"
        )
    messages = load_prompt(
        "writer",
        topic=brief.topic,
        goal=brief.goal,
        notes=brief.notes or "(none)",
        requirements="; ".join(plan.requirements) or "(none)",
        outline="\n".join(
            f"{'→' if s.id == section.id else ' '} {s.title}: {s.purpose}" for s in plan.sections
        ),
        title=section.title,
        purpose=section.purpose,
        criteria=_criteria_lines(section, rubric),
        evidence=_evidence_lines(items),
        revision=revision,
    )
    allowed = {e.id for e in items}
    text = llm.complete("writer", messages, SectionText).text.strip()

    invalid = [n for n in citations(text) if n not in allowed]
    if invalid:
        messages += [
            {"role": "assistant", "content": SectionText(text=text).model_dump_json()},
            {
                "role": "user",
                "content": f"You cited evidence that isn't listed: {invalid}. Cite only "
                f"{sorted(allowed)}, or remove the sentence if no listed evidence supports it.",
            },
        ]
        text = llm.complete("writer", messages, SectionText).text.strip()
        invalid = [n for n in citations(text) if n not in allowed]
        text = strip_citations(text, set(invalid))

    return DraftSection(
        id=section.id,
        title=section.title,
        text=text,
        cited=[n for n in citations(text) if n in allowed],
        invalid_citations=invalid,
    )


def write_draft(
    brief: Brief, plan: Plan, rubric: list[Criterion], evidence: list[Evidence], llm: LLM
) -> Draft:
    return Draft(
        sections=[write_section(brief, plan, rubric, s, evidence, llm) for s in plan.sections]
    )


def render_report(brief: Brief, draft: Draft, evidence: list[Evidence]) -> str:
    """The report as Markdown: sections, then the references they cite, each with its
    quote so a claim can be checked without opening the source."""
    by_id = {e.id: e for e in evidence}
    parts = [f"# {brief.topic}\n", f"*{brief.goal}*\n"]
    for s in draft.sections:
        parts.append(f"## {s.title}\n\n{s.text}\n")
    cited = [by_id[n] for n in draft.cited() if n in by_id]
    if cited:
        parts.append("## References\n")
        for e in cited:
            quote = f' "{e.quote}"' if e.quote else " (quote not verified)"
            level = f" [{e.evidence_level}]" if e.evidence_level else ""
            parts.append(f"[{e.id}] {e.source.reference()}.{level}{quote}")
    return "\n".join(parts) + "\n"
