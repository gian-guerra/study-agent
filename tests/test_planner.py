from pathlib import Path

import pytest
from pydantic import ValidationError

from study_agent.brief import load_brief
from study_agent.llm import FakeLLM
from study_agent.stages.planner import PlannerError, RubricDraft, make_plan, rubric_for

EXAMPLES = Path(__file__).parent.parent / "briefs" / "examples"
OS = load_brief(EXAMPLES / "operating-systems.md")  # has a rubric
CREATINE = load_brief(EXAMPLES / "creatine.md")  # doesn't

RUBRIC_DRAFT = {
    "criteria": [
        {"name": "Mechanism", "description": "Explains phosphocreatine and ATP", "weight": 40},
        {"name": "Evidence quality", "description": "Separates strong from weak", "weight": 30},
        {"name": "Dosing and safety", "description": "Loading, maintenance, risks", "weight": 25},
    ]
}  # adds up to 95: weights are scaled


def section(id: str, criteria: list[str]) -> dict:
    return {
        "id": id,
        "title": id.replace("-", " ").title(),
        "purpose": "p",
        "criteria": criteria,
        "questions": ["What is it?", "How does it work?"],
    }


def plan(*sections: dict) -> dict:
    return {"requirements": ["Skip real-time scheduling"], "sections": list(sections)}


OS_IDS = [c.id for c in OS.rubric]
FULL_PLAN = plan(section("basics", OS_IDS[:2]), section("algorithms", OS_IDS[2:]))


# --- rubric ----------------------------------------------------------------------------------


def test_a_brief_with_a_rubric_keeps_it_and_calls_no_model():
    llm = FakeLLM({})
    rubric, generated = rubric_for(OS, llm)
    assert rubric == OS.rubric
    assert generated is False
    assert llm.calls == []


def test_a_brief_without_a_rubric_gets_a_generated_one():
    llm = FakeLLM({"planner": [RUBRIC_DRAFT]})
    rubric, generated = rubric_for(CREATINE, llm)
    assert generated is True
    assert [c.id for c in rubric] == ["mechanism", "evidence-quality", "dosing-and-safety"]
    assert sum(c.weight for c in rubric) == pytest.approx(1)
    assert rubric[0].weight == pytest.approx(40 / 95)
    prompt = llm.calls[0].messages[-1]["content"]
    assert "Creatine supplementation" in prompt and "brand comparisons" in prompt


@pytest.mark.parametrize(
    "criteria",
    [
        RUBRIC_DRAFT["criteria"][:2],  # too few
        [*RUBRIC_DRAFT["criteria"], {**RUBRIC_DRAFT["criteria"][0], "weight": 10}],  # duplicate
    ],
)
def test_invalid_rubric_drafts_are_rejected(criteria: list[dict]):
    # A validation error makes the LLM client retry with the error message.
    with pytest.raises(ValidationError):
        RubricDraft.model_validate({"criteria": criteria})


# --- plan ------------------------------------------------------------------------------------


def test_plan_that_covers_every_criterion_is_accepted_first_time():
    llm = FakeLLM({"planner": [FULL_PLAN]})
    result = make_plan(OS, OS.rubric, llm)
    assert [s.id for s in result.sections] == ["basics", "algorithms"]
    assert len(llm.calls) == 1
    prompt = llm.calls[0].messages[-1]["content"]
    assert all(f"- {i}:" in prompt for i in OS_IDS)  # the model sees the exact ids


def test_plan_missing_a_criterion_gets_one_fix():
    incomplete = plan(section("basics", OS_IDS[:2]), section("algorithms", [OS_IDS[2]]))
    llm = FakeLLM({"planner": [incomplete, FULL_PLAN]})
    result = make_plan(OS, OS.rubric, llm)
    assert not result.uncovered(OS.rubric)
    fix = llm.calls[1].messages[-1]["content"]
    assert OS_IDS[3] in fix and "no section serves" in fix


def test_plan_with_an_invented_criterion_gets_one_fix():
    invented = plan(section("basics", OS_IDS[:2]), section("algorithms", [*OS_IDS[2:], "vibes"]))
    llm = FakeLLM({"planner": [invented, FULL_PLAN]})
    make_plan(OS, OS.rubric, llm)
    assert "'vibes'" in llm.calls[1].messages[-1]["content"]


def test_plan_still_invalid_after_the_fix_fails_loudly():
    incomplete = plan(section("basics", OS_IDS[:1]))
    llm = FakeLLM({"planner": [incomplete, incomplete]})
    with pytest.raises(PlannerError, match="still invalid"):
        make_plan(OS, OS.rubric, llm)


def test_generated_levels_become_the_criterion_levels():
    criteria = [
        {**c, "levels": [{"level": "Excellent", "text": "names each mechanism"}]} if n == 0 else c
        for n, c in enumerate(RUBRIC_DRAFT["criteria"])
    ]
    rubric = RubricDraft.model_validate({"criteria": criteria}).to_criteria()
    assert rubric[0].levels == {"Excellent": "names each mechanism"}
    assert rubric[1].levels == {}
