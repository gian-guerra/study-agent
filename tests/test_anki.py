"""Anki export: a file Anki imports with no settings to choose."""

import csv
import io

from study_agent.exports.anki import render_anki
from study_agent.state import Brief, Cheatsheet, Concept, Evidence, Question, Source, Term

BRIEF = Brief(topic="Creatine: dosing", goal="g", outputs=["cheatsheet"])
EVIDENCE = [
    Evidence(
        id=1,
        claim="c",
        source=Source(kind="paper", title="T", authors=["Ana Silva"], year=2024, url="https://x"),
    ),
    Evidence(id=2, claim="c", source=Source(kind="library", title="notes.pdf", page=7)),
]
SHEET = Cheatsheet(
    topic="t",
    concepts=[Concept(name="PCr", plain="p", analogy="a", definition="d", example="e", why="w")],
    self_test=[
        Question(
            question='Why does "loading" use 20 g, not 5 g?',
            answer="It saturates muscle stores in ~5 days [1][2], vs 3-4 weeks.",
            evidence=[1, 2],
        ),
        Question(question="Is creatine < 3 g useful?", answer="Not shown.\nNo trial tested it."),
    ],
    glossary=[Term(term="Creatinine", definition="A waste product, measured in µmol/L [2].")],
)


def parse(text: str):
    headers = [line for line in text.splitlines() if line.startswith("#")]
    body = "\n".join(line for line in text.split("\n") if not line.startswith("#"))
    return headers, list(csv.reader(io.StringIO(body)))


def test_the_headers_tell_anki_everything():
    headers, _ = parse(render_anki(BRIEF, SHEET, EVIDENCE))
    assert headers == [
        "#separator:Comma",
        "#html:true",
        "#notetype:Basic",
        "#deck:Study agent::Creatine: dosing",
        "#columns:GUID,Front,Back,Tags",
        "#guid column:1",
        "#tags column:4",
    ]


def test_cards_survive_commas_quotes_line_breaks_and_html():
    _, rows = parse(render_anki(BRIEF, SHEET, EVIDENCE))
    assert len(rows) == 3 and all(len(r) == 4 for r in rows)
    loading, small, term = rows
    assert loading[1] == "Why does &quot;loading&quot; use 20 g, not 5 g?"
    # Evidence numbers become the sources' short citations, under the answer.
    assert loading[2] == (
        "It saturates muscle stores in ~5 days, vs 3-4 weeks."
        "<br><br><small>Source: Silva 2024; notes.pdf, p. 7</small>"
    )
    assert small[1] == "Is creatine &lt; 3 g useful?"
    assert small[2] == "Not shown.\nNo trial tested it."  # quoted, so one field
    assert term[1:] == [
        "Creatinine",
        "A waste product, measured in µmol/L.<br><br><small>Source: notes.pdf, p. 7</small>",
        "creatine-dosing glossary",
    ]
    assert loading[3] == "creatine-dosing self-test"


def test_ids_are_stable_so_reimporting_updates_cards():
    _, first = parse(render_anki(BRIEF, SHEET, EVIDENCE))
    edited = SHEET.model_copy(
        update={"self_test": [SHEET.self_test[0].model_copy(update={"answer": "A better answer."})]}
    )
    _, second = parse(render_anki(BRIEF, edited, EVIDENCE))
    assert second[0][0] == first[0][0]  # same question, same card
    assert len({r[0] for r in first}) == 3  # different cards, different ids
    other = BRIEF.model_copy(update={"topic": "Sleep"})
    assert parse(render_anki(other, SHEET, EVIDENCE))[1][0][0] != first[0][0]
