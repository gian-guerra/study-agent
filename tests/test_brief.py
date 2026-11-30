from pathlib import Path

import pytest

from study_agent.brief import BriefError, load_brief

EXAMPLES = Path(__file__).parent.parent / "briefs" / "examples"


def write(tmp_path: Path, text: str, name: str = "brief.md") -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def test_example_with_a_rubric():
    brief = load_brief(EXAMPLES / "operating-systems.md")
    assert brief.slug == "operating-systems-cpu-scheduling"
    assert brief.outputs == ["report", "cheatsheet"]
    assert brief.library == "all"
    assert brief.web is False
    assert [c.id for c in brief.rubric] == [
        "core-concepts",
        "scheduling-criteria",
        "algorithms",
        "trade-offs-and-problems",
    ]
    assert sum(c.weight for c in brief.rubric) == pytest.approx(1)
    assert "uniprocessor" in brief.notes


def test_example_without_a_rubric():
    brief = load_brief(EXAMPLES / "creatine.md")
    assert brief.rubric is None  # the planner writes one
    assert brief.library == []
    assert brief.web is True


def test_defaults(tmp_path: Path):
    brief = load_brief(write(tmp_path, "---\ntopic: T\ngoal: G\n---\n"))
    assert brief.outputs == ["report"]
    assert brief.library == []
    assert brief.web is True
    assert brief.notes == ""


def test_rubric_path_is_relative_to_the_brief(tmp_path: Path):
    (tmp_path / "rubrics").mkdir()
    write(tmp_path, "## Only criterion\n", "rubrics/r.md")
    brief = load_brief(write(tmp_path, "---\ntopic: T\ngoal: G\nrubric: rubrics/r.md\n---\n"))
    assert brief.rubric[0].weight == 1


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("Just notes, no front matter.", "no front matter"),
        ("---\ntopic: [unclosed\n---\n", "invalid front matter"),
        ("---\ngoal: G\n---\n", "topic: Field required"),
        ("---\ntopic: T\ngoal: G\noutputs: [report, slides]\n---\n", "outputs.1"),
        ("---\ntopic: T\ngoal: G\noutputs: [report, report]\n---\n", "duplicates"),
        ("---\ntopic: T\ngoal: G\nwbe: true\n---\n", "wbe: Extra inputs"),
        ("---\ntopic: T\ngoal: G\nrubric: missing.md\n---\n", "rubric file not found"),
        ("---\ntopic: T\ngoal: G\nnotes: hi\n---\n", "write notes in the body"),
    ],
)
def test_invalid_briefs_fail_with_a_readable_message(tmp_path: Path, text: str, message: str):
    with pytest.raises(BriefError, match=message):
        load_brief(write(tmp_path, text))


def test_invalid_rubric_names_the_rubric_file(tmp_path: Path):
    write(tmp_path, "## A (60%)\n## B (60%)\n", "bad.rubric.md")
    with pytest.raises(BriefError, match=r"bad\.rubric\.md: weights add up to 120%"):
        load_brief(write(tmp_path, "---\ntopic: T\ngoal: G\nrubric: bad.rubric.md\n---\n"))


def test_missing_file():
    with pytest.raises(BriefError, match="can't read brief"):
        load_brief(Path("nope.md"))
