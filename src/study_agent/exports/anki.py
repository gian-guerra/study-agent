"""Anki cards from the cheatsheet: self-test questions and glossary terms.

The file imports with no settings to choose (Anki 2.1.55+), because its header lines tell
Anki everything: separator, note type, deck, which column holds the tags and which the ID.

- **Note type Basic** (Front, Back), the one every Anki has. The source goes on the back,
  under the answer, instead of a third column Basic has no field for.
- **A stable ID per card** (from the topic and the front), so importing a regenerated
  cheatsheet updates the cards instead of duplicating them and keeps their review history.
- **Tags:** the topic slug, so each topic stays its own group, plus the card kind.
- Evidence numbers in answers ("[3]") become short citations ("Cheng 2013"): a card is read
  on its own, without the cheatsheet's numbered sources.
"""

import csv
import hashlib
import html
import io
import re

from study_agent.state import Brief, Cheatsheet, Evidence

CITATION = re.compile(r"\s*\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def _cite(text: str, by_id: dict[int, Evidence]) -> tuple[str, list[str]]:
    """Text without evidence numbers, and the sources they pointed to."""
    sources: list[str] = []
    for match in CITATION.finditer(text):
        for n in re.split(r"\s*[,;]\s*", match[1]):
            e = by_id.get(int(n))
            if e and (ref := e.source.citation()) not in sources:
                sources.append(ref)
    return CITATION.sub("", text).strip(), sources


def _back(answer: str, sources: list[str]) -> str:
    back = html.escape(answer)
    if sources:
        back += f"<br><br><small>Source: {html.escape('; '.join(sources))}</small>"
    return back


def _guid(slug: str, front: str) -> str:
    return hashlib.sha1(f"study-agent:{slug}:{front}".encode()).hexdigest()[:16]


def anki_cards(brief: Brief, sheet: Cheatsheet, evidence: list[Evidence]) -> list[list[str]]:
    """Rows of [guid, front, back, tags]."""
    by_id = {e.id: e for e in evidence}
    rows = []
    for q in sheet.self_test:
        answer, sources = _cite(q.answer, by_id)
        front = html.escape(q.question)
        rows.append(
            [_guid(brief.slug, front), front, _back(answer, sources), f"{brief.slug} self-test"]
        )
    for t in sheet.glossary:
        definition, sources = _cite(t.definition, by_id)
        front = html.escape(t.term)
        rows.append(
            [_guid(brief.slug, front), front, _back(definition, sources), f"{brief.slug} glossary"]
        )
    return rows


def render_anki(brief: Brief, sheet: Cheatsheet, evidence: list[Evidence]) -> str:
    deck = brief.topic.replace("::", ":")  # "::" makes subdecks in Anki
    out = io.StringIO()
    out.write(
        "#separator:Comma\n"
        "#html:true\n"
        "#notetype:Basic\n"
        f"#deck:Study agent::{deck}\n"
        "#columns:GUID,Front,Back,Tags\n"
        "#guid column:1\n"
        "#tags column:4\n"
    )
    writer = csv.writer(out, lineterminator="\n")
    writer.writerows(anki_cards(brief, sheet, evidence))
    return out.getvalue()
