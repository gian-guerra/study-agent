from pathlib import Path

import pytest

from study_agent.prompts import PromptError, load_prompt


def prompt(tmp_path: Path, text: str) -> Path:
    (tmp_path / "stage.md").write_text(text)
    return tmp_path


def test_system_and_user_parts_with_variables(tmp_path: Path):
    d = prompt(tmp_path, "[system]\nYou plan.\n\n[user]\nTopic: $topic\nGoal: ${goal}.\n")
    assert load_prompt("stage", d, topic="Creatine", goal="dosing") == [
        {"role": "system", "content": "You plan."},
        {"role": "user", "content": "Topic: Creatine\nGoal: dosing."},
    ]


def test_literal_dollar_and_json_braces(tmp_path: Path):
    d = prompt(tmp_path, '[user]\nCosts $$5. Example: {"a": 1}\n')
    assert load_prompt("stage", d)[0]["content"] == 'Costs $5. Example: {"a": 1}'


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[user]\nTopic: $topic\n", "needs the variable 'topic'"),
        ("[system]\nOnly a system part.\n", "no \\[user\\] part"),
        ("Intro\n[user]\nhi\n", "text before"),
        ("[user]\nCosts $5\n", "write a literal"),
    ],
)
def test_invalid_prompts(tmp_path: Path, text: str, message: str):
    with pytest.raises(PromptError, match=message):
        load_prompt("stage", prompt(tmp_path, text))


def test_unknown_prompt(tmp_path: Path):
    with pytest.raises(PromptError, match="no prompt named 'nope'"):
        load_prompt("nope", tmp_path)
