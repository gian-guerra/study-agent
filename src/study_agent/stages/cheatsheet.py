"""The cheatsheet: a one-to-two page study sheet from the merged evidence, checked and fixed
before I study from it.

Built in small calls a local model can handle: pick the concepts, write each concept from
its own evidence, then the links, confusions, glossary and self-test. Facts cite evidence
numbers, checked in code as in the writer: a number that isn't evidence is removed and
recorded. The concept map is drawn in code from the links, so the Mermaid always parses.

The check (`check_cheatsheet`) does in code what code can do exactly: jargon in the "plain
words" line, a concept named before it is explained, the two-page limit, outline sections no
concept covers. A model (the evaluator role, a different prompt) checks each concept against
its evidence, and the sheet for undefined terms and recall-only self-test questions. Fixes
are targeted: `revise_cheatsheet` rewrites only the concepts, extras or sections they name.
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
    SheetCheck,
    SheetFix,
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


class FieldVerdict(Model):
    field: str
    verdict: str  # oversimplified, unsupported or wrong
    explanation: str = ""


class ConceptCheck(Model):
    verdicts: list[FieldVerdict] = []


class SheetReview(Model):
    undefined_terms: list[str] = []
    recall_questions: list[int] = []


MAX_CONCEPTS = 8
CONCEPT_SHARE = 0.6  # of the two pages: the concepts are the point, the extras support them


def _concept_words(c: Concept) -> int:
    return len(" ".join([c.name, c.plain, c.analogy, c.definition, c.example, c.why]).split())


# --- Writing ---------------------------------------------------------------------------------


def _revision(previous: str, fixes: list[str]) -> str:
    if not fixes:
        return ""
    return (
        "\nRevise this existing version. Apply these fixes and keep everything else that is "
        "correct:\n" + "\n".join(f"- {f}" for f in fixes) + f"\n\nExisting version:\n{previous}"
    )


def _pick(brief: Brief, plan: Plan, evidence: list[Evidence], llm: LLM) -> ConceptPlan:
    return llm.complete(
        "writer",
        load_prompt(
            "cheatsheet_concepts",
            topic=brief.topic,
            goal=brief.goal,
            notes=brief.notes or "(none)",
            outline="\n".join(f"- {s.title}: {s.purpose}" for s in plan.sections),
            evidence="\n".join(f"[{e.id}] {e.claim}" for e in evidence),
        ),
        ConceptPlan,
    )


def _concept(
    brief: Brief,
    name: str,
    items: list[Evidence],
    llm: LLM,
    analogies: list[str],
    invalid: set[int],
    previous: Concept | None = None,
    fixes: list[str] | None = None,
) -> Concept:
    fields_ = {"plain", "analogy", "definition", "example", "why"}
    old = previous.model_dump_json(include=fields_) if previous else ""
    text = llm.complete(
        "writer",
        load_prompt(
            "cheatsheet_concept",
            topic=brief.topic,
            goal=brief.goal,
            notes=brief.notes or "(none)",
            concept=name,
            analogies="; ".join(analogies) or "(none yet)",
            evidence=evidence_lines(items),
            revision=_revision(old, fixes or []) if previous else "",
        ),
        ConceptText,
    )
    allowed = {e.id for e in items}
    fields = {f: getattr(text, f) for f in ("definition", "example", "why")}
    bad = {n for t in fields.values() for n in citations(t)} - allowed
    invalid |= bad
    fields = {f: strip_citations(t, bad) for f, t in fields.items()}
    cited = sorted({n for t in fields.values() for n in citations(t)} & allowed)
    return Concept(
        name=name,
        plain=text.plain,
        analogy=text.analogy,
        evidence=cited,
        given=sorted(allowed),
        **fields,
    )


def _extras(
    brief: Brief,
    concepts: list[Concept],
    by_id: dict[int, Evidence],
    llm: LLM,
    invalid: set[int],
    previous: Cheatsheet | None = None,
    fixes: list[str] | None = None,
) -> dict:
    used = sorted({n for c in concepts for n in c.given} & set(by_id))
    old = (
        previous.model_dump_json(include={"links", "confusions", "glossary", "self_test"})
        if previous
        else ""
    )
    extras = llm.complete(
        "writer",
        load_prompt(
            "cheatsheet_extras",
            topic=brief.topic,
            goal=brief.goal,
            concepts="\n".join(f"- {c.name}: {c.definition}" for c in concepts),
            evidence=evidence_lines([by_id[n] for n in used]),
            revision=_revision(old, fixes or []) if previous else "",
        ),
        Extras,
    )
    allowed, names = set(used), {c.name for c in concepts}

    def clean(text: str) -> str:
        bad = set(citations(text)) - allowed
        invalid.update(bad)
        return strip_citations(text, bad)

    return {
        "links": [k for k in extras.links if k.source in names and k.target in names],
        "confusions": [
            Confusion(confusion=c.confusion, because=(b := clean(c.because)), evidence=_ids(b))
            for c in extras.confusions
        ],
        "glossary": extras.glossary,
        "self_test": [
            Question(question=q.question, answer=(a := clean(q.answer)), evidence=_ids(a))
            for q in extras.self_test
        ],
    }


def write_cheatsheet(brief: Brief, plan: Plan, evidence: list[Evidence], llm: LLM) -> Cheatsheet:
    by_id = {e.id: e for e in evidence}
    picked = _pick(brief, plan, evidence, llm)
    invalid: set[int] = set()
    concepts: list[Concept] = []
    for pick in picked.concepts[:MAX_CONCEPTS]:
        items = [by_id[n] for n in pick.evidence if n in by_id]
        if not items:  # a concept with no evidence can't be taught from the evidence
            continue
        analogies = [c.analogy for c in concepts]
        concepts.append(_concept(brief, pick.name, items, llm, analogies, invalid))
    if not concepts:
        raise ValueError("no concept had evidence to explain it")
    extras = _extras(brief, concepts, by_id, llm, invalid)
    return Cheatsheet(
        topic=picked.topic, concepts=concepts, invalid_citations=sorted(invalid), **extras
    )


def _ids(text: str) -> list[int]:
    return sorted(set(citations(text)))


# --- Checking --------------------------------------------------------------------------------


def _uses(term: str, text: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.I))


def check_cheatsheet(
    brief: Brief,
    plan: Plan,
    sheet: Cheatsheet,
    evidence: list[Evidence],
    llm: LLM,
    max_words: int = 1100,
) -> SheetCheck:
    by_id = {e.id: e for e in evidence}
    check = SheetCheck()

    def fix(target: str, text: str) -> None:
        check.fixes.append(SheetFix(target=target, fix=text))

    # Jargon, in code: "in plain words" must be plain, and no concept may lean on a later one.
    terms = [t.term for t in sheet.glossary]
    for n, c in enumerate(sheet.concepts):
        jargon = [t for t in terms if t.lower() != c.name.lower() and _uses(t, c.plain)]
        if jargon:
            check.jargon += len(jargon)
            fix(
                f"concept:{c.name}",
                f"'In plain words' uses {', '.join(repr(t) for t in jargon)}: say it in "
                "everyday words, without technical terms.",
            )
        for m, later in enumerate(sheet.concepts[n + 1 :], n + 2):
            if _uses(later.name, f"{c.plain} {c.definition}"):
                check.jargon += 1
                fix(
                    f"concept:{c.name}",
                    f"It uses '{later.name}' before that is explained (concept {m}): explain "
                    "it in a few words here, or say it without the term.",
                )

    # Two pages. A vague "be shorter" loses to accuracy fixes, which add qualifications, so
    # each part gets a word budget: concepts share most of the page, the extras the rest.
    check.words = len(render_cheatsheet(brief, sheet, []).split())
    if check.words > max_words:
        budget = int(max_words * CONCEPT_SHARE / len(sheet.concepts))
        for c in sheet.concepts:
            words = _concept_words(c)
            if words > budget:
                fix(
                    f"concept:{c.name}",
                    f"The cheatsheet is {check.words} words, over its two-page limit of "
                    f"{max_words}. This concept is {words} words: cut it to at most {budget}, "
                    f"about {budget // 5} per field, keeping the citations.",
                )
        extras = check.words - sum(_concept_words(c) for c in sheet.concepts)
        if extras > max_words * (1 - CONCEPT_SHARE):
            fix(
                "extras",
                f"The links, confusions, glossary and self-test are {extras} words: cut them to "
                f"at most {round(max_words * (1 - CONCEPT_SHARE))}. At most 6 questions with "
                "one-sentence answers, 3 confusions, and only the terms a beginner needs.",
            )

    # Coverage: a section with evidence that no concept draws on.
    covered = {s for c in sheet.concepts for n in c.given if n in by_id for s in by_id[n].sections}
    for section in plan.sections:
        has_evidence = any(section.id in e.sections for e in evidence)
        if has_evidence and section.id not in covered:
            check.uncovered.append(section.id)
            fix(f"section:{section.id}", f"No concept covers '{section.title}'.")

    # Accuracy, by the evaluator: each concept against the evidence it was written from.
    for c in sheet.concepts:
        items = [by_id[n] for n in c.given if n in by_id]
        result = llm.complete(
            "evaluator",
            load_prompt(
                "cheatsheet_check_concept",
                concept=c.name,
                definition=c.definition,
                example=c.example,
                why=c.why,
                evidence=evidence_lines(items),
            ),
            ConceptCheck,
        )
        for v in result.verdicts:
            if v.verdict == "supported":
                continue
            check.unsupported += 1
            fix(
                f"concept:{c.name}",
                f"'{v.field}' is {v.verdict}: {v.explanation} Correct it to what the evidence "
                "says, with its citation.",
            )

    # Undefined terms and recall-only questions, by the evaluator.
    review = llm.complete(
        "evaluator",
        load_prompt(
            "cheatsheet_check_sheet",
            topic=brief.topic,
            notes=brief.notes or "(none)",
            sheet=render_cheatsheet(brief, sheet, []),
        ),
        SheetReview,
    )
    known = {t.lower() for t in terms} | {c.name.lower() for c in sheet.concepts}
    undefined = [t for t in review.undefined_terms if t.lower() not in known]
    if undefined:
        check.jargon += len(undefined)
        fix("extras", f"Add to the glossary: {', '.join(undefined)}.")
    recall = [n for n in review.recall_questions if 1 <= n <= len(sheet.self_test)]
    if recall:
        check.recall_questions = len(recall)
        fix(
            "extras",
            f"Self-test questions {', '.join(map(str, recall))} only test recall: rewrite them "
            "so the learner must explain, compare, predict or apply.",
        )
    return check


# --- Fixing ----------------------------------------------------------------------------------


def revise_cheatsheet(
    brief: Brief,
    plan: Plan,
    sheet: Cheatsheet,
    evidence: list[Evidence],
    check: SheetCheck,
    llm: LLM,
) -> Cheatsheet:
    """Rewrite only what the fixes name. Concepts first, so the extras see the new ones."""
    by_id = {e.id: e for e in evidence}
    invalid = set(sheet.invalid_citations)
    targets: dict[str, list[str]] = {}
    for f in check.fixes:
        targets.setdefault(f.target, []).append(f.fix)

    concepts = []
    for c in sheet.concepts:
        fixes = targets.get(f"concept:{c.name}")
        if not fixes:
            concepts.append(c)
            continue
        items = [by_id[n] for n in c.given if n in by_id]
        analogies = [o.analogy for o in sheet.concepts if o is not c]
        concepts.append(_concept(brief, c.name, items, llm, analogies, invalid, c, fixes))

    for section in plan.sections:
        if f"section:{section.id}" not in targets or len(concepts) >= MAX_CONCEPTS:
            continue
        items = [e for e in evidence if section.id in e.sections]
        one = Plan(requirements=[], sections=[section])
        names = {c.name.lower() for c in concepts}
        pick = next(
            (p for p in _pick(brief, one, items, llm).concepts if p.name.lower() not in names),
            None,
        )
        chosen = [by_id[n] for n in (pick.evidence if pick else []) if n in by_id]
        if pick and chosen:
            analogies = [c.analogy for c in concepts]
            concepts.append(_concept(brief, pick.name, chosen, llm, analogies, invalid))

    redo_extras = "extras" in targets or concepts != sheet.concepts
    extras = (
        _extras(brief, concepts, by_id, llm, invalid, sheet, targets.get("extras", []))
        if redo_extras
        else sheet.model_dump(include={"links", "confusions", "glossary", "self_test"})
    )
    return Cheatsheet(
        topic=sheet.topic, concepts=concepts, invalid_citations=sorted(invalid), **extras
    )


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
