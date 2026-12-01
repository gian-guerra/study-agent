"""The cheatsheet: a one-to-two page study sheet from the merged evidence.

Built in small calls a local model can handle: pick the concepts, write each concept from
its own evidence, then the links, confusions, glossary and self-test. Facts cite evidence
numbers, checked in code as in the writer: a number that isn't evidence is removed and
recorded. The concept map is drawn in code from the links, so the Mermaid always parses.
"""

import re

from pydantic import Field

from study_agent.llm import LLM
from study_agent.prompts import load_prompt
from study_agent.stages.writer import citations, evidence_lines, strip_citations
from study_agent.state import (
    Brief,
    Cheatsheet,
    Concept,
    Confusion,
    Evidence,
    Link,
    Model,
    Plan,
    Question,
    Term,
)

# --- What the model returns ------------------------------------------------------------------


class ConceptPick(Model):
    name: str = Field(min_length=1)
    evidence: list[int] = []


class ConceptPlan(Model):
    topic: str = Field(min_length=1)
    concepts: list[ConceptPick] = Field(min_length=1)


class ConceptText(Model):
    plain: str
    analogy: str
    definition: str
    example: str
    why: str
    evidence: list[int] = []


class Extras(Model):
    links: list[Link] = []
    confusions: list[Confusion] = []
    glossary: list[Term] = []
    self_test: list[Question] = []


MAX_CONCEPTS = 8


def write_cheatsheet(brief: Brief, plan: Plan, evidence: list[Evidence], llm: LLM) -> Cheatsheet:
    by_id = {e.id: e for e in evidence}
    claims = "\n".join(f"[{e.id}] {e.claim}" for e in evidence)
    picked = llm.complete(
        "writer",
        load_prompt(
            "cheatsheet_concepts",
            topic=brief.topic,
            goal=brief.goal,
            notes=brief.notes or "(none)",
            outline="\n".join(f"- {s.title}: {s.purpose}" for s in plan.sections),
            evidence=claims,
        ),
        ConceptPlan,
    )

    invalid: set[int] = set()
    concepts = []
    for pick in picked.concepts[:MAX_CONCEPTS]:
        items = [by_id[n] for n in pick.evidence if n in by_id]
        if not items:  # a concept with no evidence can't be taught from the evidence
            continue
        text = llm.complete(
            "writer",
            load_prompt(
                "cheatsheet_concept",
                topic=brief.topic,
                goal=brief.goal,
                notes=brief.notes or "(none)",
                concept=pick.name,
                analogies="; ".join(c.analogy for c in concepts) or "(none yet)",
                evidence=evidence_lines(items),
            ),
            ConceptText,
        )
        allowed = {e.id for e in items}
        fields = {f: getattr(text, f) for f in ("definition", "example", "why")}
        bad = {n for t in fields.values() for n in citations(t)} - allowed
        invalid |= bad
        fields = {f: strip_citations(t, bad) for f, t in fields.items()}
        cited = sorted({n for t in fields.values() for n in citations(t)} & allowed)
        concepts.append(
            Concept(
                name=pick.name, plain=text.plain, analogy=text.analogy, evidence=cited, **fields
            )
        )
    if not concepts:
        raise ValueError("no concept had evidence to explain it")

    used = sorted(
        {n for c in concepts for n in c.evidence}
        | {n for p in picked.concepts for n in p.evidence if n in by_id}
    )
    extras = llm.complete(
        "writer",
        load_prompt(
            "cheatsheet_extras",
            topic=brief.topic,
            goal=brief.goal,
            concepts="\n".join(f"- {c.name}: {c.definition}" for c in concepts),
            evidence=evidence_lines([by_id[n] for n in used]),
        ),
        Extras,
    )
    allowed = set(used)
    names = {c.name for c in concepts}

    def clean(text: str) -> str:
        bad = set(citations(text)) - allowed
        invalid.update(bad)
        return strip_citations(text, bad)

    confusions = [
        Confusion(confusion=c.confusion, because=(b := clean(c.because)), evidence=_ids(b))
        for c in extras.confusions
    ]
    questions = [
        Question(question=q.question, answer=(a := clean(q.answer)), evidence=_ids(a))
        for q in extras.self_test
    ]
    return Cheatsheet(
        topic=picked.topic,
        concepts=concepts,
        links=[k for k in extras.links if k.source in names and k.target in names],
        confusions=confusions,
        glossary=extras.glossary,
        self_test=questions,
        invalid_citations=sorted(invalid),
    )


def _ids(text: str) -> list[int]:
    return sorted(set(citations(text)))


# --- Markdown --------------------------------------------------------------------------------


def render_cheatsheet(brief: Brief, sheet: Cheatsheet, evidence: list[Evidence]) -> str:
    by_id = {e.id: e for e in evidence}
    out = [f"# {brief.topic}: cheatsheet\n", f"**In one sentence:** {sheet.topic}\n"]

    out.append("## Key concepts\n")
    for n, c in enumerate(sheet.concepts, 1):
        out += [
            f"### {n}. {c.name}\n",
            f"- **In plain words:** {c.plain}",
            f"- **Think of it as:** {c.analogy}",
            f"- **Definition:** {c.definition}",
            f"- **Example:** {c.example}",
            f"- **Why it matters:** {c.why}\n",
        ]

    ids = {c.name: f"c{n}" for n, c in enumerate(sheet.concepts, 1)}
    links = [k for k in sheet.links if k.source in ids and k.target in ids]
    if links:
        out.append("## How they connect\n")
        out.append("```mermaid\nflowchart LR")
        out += [f'    {ids[c.name]}["{_label(c.name)}"]' for c in sheet.concepts]
        out += [f'    {ids[k.source]} -->|"{_label(k.how)}"| {ids[k.target]}' for k in links]
        out.append("```\n")
        out += [f"- {k.source} → {k.how} → {k.target}" for k in links]
        out.append("")

    if sheet.confusions:
        out.append("## Common confusions\n")
        out += [f"- **{c.confusion}.** {c.because}" for c in sheet.confusions]
        out.append("")

    if sheet.glossary:
        out.append("## Glossary\n")
        out += [f"- **{t.term}:** {t.definition}" for t in sheet.glossary]
        out.append("")

    if sheet.self_test:
        out.append("## Self-test\n")
        out += [f"{n}. {q.question}" for n, q in enumerate(sheet.self_test, 1)]
        out.append("\n<details><summary>Answers</summary>\n")
        out += [f"{n}. {q.answer}" for n, q in enumerate(sheet.self_test, 1)]
        out.append("\n</details>\n")

    # One line per source: several evidence numbers often come from the same paper.
    sources: dict[str, list[int]] = {}
    for n in sheet.cited():
        if n in by_id:
            e = by_id[n]
            level = f" [{e.evidence_level}]" if e.evidence_level else ""
            sources.setdefault(f"{e.source.reference()}.{level}", []).append(n)
    if sources:
        out.append("## Sources\n")
        out += [f"{''.join(f'[{n}]' for n in ids)} {ref}" for ref, ids in sources.items()]
    return "\n".join(out) + "\n"


def _label(text: str) -> str:
    # Mermaid labels break on quotes and brackets.
    return re.sub(r'["\[\]{}|<>]', "", text).strip()
