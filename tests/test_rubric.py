import pytest

from study_agent.rubric import RubricError, parse_rubric, render_rubric

RUBRIC = """
# Rubric: anything here is ignored

Intro text, also ignored.

## Core concepts (25%)
Defines the key terms.
Precisely.

- Excellent: every term defined
- Poor: none defined

## Worked examples (75%)
One per algorithm.
"""


def test_parses_criteria_weights_descriptions_and_levels():
    concepts, examples = parse_rubric(RUBRIC)
    assert concepts.id == "core-concepts"
    assert concepts.name == "Core concepts"
    assert concepts.weight == 0.25
    assert concepts.description == "Defines the key terms. Precisely."
    assert concepts.levels == {"Excellent": "every term defined", "Poor": "none defined"}
    assert examples.weight == 0.75
    assert examples.levels == {}


def test_without_weights_every_criterion_weighs_the_same():
    criteria = parse_rubric("## A\n## B\n## C\n")
    assert [c.weight for c in criteria] == pytest.approx([1 / 3] * 3)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("Just some text, no headings.", "no criteria"),
        ("## A (50%)\n## B\n", "every criterion or to none"),
        ("## A (50%)\n## B (30%)\n", "add up to 80%"),
        ("## Core concepts\n## core concepts\n", "same name"),
    ],
)
def test_rejects_invalid_rubrics(text: str, message: str):
    with pytest.raises(RubricError, match=message):
        parse_rubric(text)


def test_render_then_parse_gives_the_same_rubric():
    # The approval pause writes a generated rubric, I edit it, and it is read back.
    criteria = parse_rubric(RUBRIC)
    assert parse_rubric(render_rubric(criteria)) == criteria


def test_render_then_parse_survives_weights_that_dont_divide_evenly():
    criteria = parse_rubric("## A\n## B\n## C\n")  # 33.3% each when rendered
    assert parse_rubric(render_rubric(criteria)) == pytest.approx(criteria)
