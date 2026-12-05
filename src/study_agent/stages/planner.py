"""The planner: turns a brief into a rubric (when the brief has none) and a research plan.

Two steps, so that the rubric approval pause (PER-22) can sit between them: I edit the
rubric before an outline exists, and the outline is always built from the final rubric.
"""

from pydantic import Field, model_validator

from study_agent.llm import LLM
from study_agent.prompts import load_prompt
from study_agent.state import Brief, Criterion, Model, Plan, slugify


class PlannerError(RuntimeError):
    pass


# --- Rubric ----------------------------------------------------------------------------------


class LevelDraft(Model):
    level: str  # e.g. "Excellent"
    text: str


class CriterionDraft(Model):
    """A criterion as the model writes it: a whole-number weight, no id. Levels are a list,
    not a dict: OpenAI's strict structured outputs reject free-form objects."""

    name: str = Field(min_length=1, max_length=80)
    description: str = Field(min_length=1)
    weight: int = Field(ge=1, le=100)  # percent
    levels: list[LevelDraft] = []


class RubricDraft(Model):
    criteria: list[CriterionDraft] = Field(min_length=3, max_length=8)

    @model_validator(mode="after")
    def _distinct_names(self) -> "RubricDraft":
        ids = [slugify(c.name) for c in self.criteria]
        if len(set(ids)) != len(ids):
            raise ValueError("two criteria have the same name")
        return self

    def to_criteria(self) -> list[Criterion]:
        # Weights that don't quite add up to 100 are scaled rather than rejected.
        total = sum(c.weight for c in self.criteria)
        return [
            Criterion(
                id=slugify(c.name),
                name=c.name,
                description=c.description,
                weight=c.weight / total,
                levels={lv.level: lv.text for lv in c.levels},
            )
            for c in self.criteria
        ]


def write_rubric(brief: Brief, llm: LLM) -> list[Criterion]:
    messages = load_prompt(
        "rubric", topic=brief.topic, goal=brief.goal, notes=brief.notes or "(none)"
    )
    return llm.complete("planner", messages, RubricDraft).to_criteria()


def rubric_for(brief: Brief, llm: LLM) -> tuple[list[Criterion], bool]:
    """The brief's rubric, or a generated one. The flag says whether it was generated, which
    is when the run pauses for approval."""
    if brief.rubric:
        return brief.rubric, False
    return write_rubric(brief, llm), True


# --- Plan ------------------------------------------------------------------------------------


def plan_problems(plan: Plan, rubric: list[Criterion]) -> list[str]:
    problems = []
    if uncovered := plan.uncovered(rubric):
        problems.append(f"no section serves these criteria: {uncovered}")
    if unknown := plan.unknown_criteria(rubric):
        problems.append(f"sections refer to criteria that don't exist: {unknown}")
    return problems


def make_plan(brief: Brief, rubric: list[Criterion], llm: LLM) -> Plan:
    """Outline and research questions that serve every criterion. If the first plan leaves
    a criterion out or invents one, the model gets one chance to fix it."""
    criteria = "\n".join(
        f"- {c.id}: {c.name}, {round(c.weight * 100)}%. {c.description}" for c in rubric
    )
    messages = load_prompt(
        "plan",
        topic=brief.topic,
        goal=brief.goal,
        notes=brief.notes or "(none)",
        rubric=criteria,
    )
    plan = llm.complete("planner", messages, Plan)

    if problems := plan_problems(plan, rubric):
        messages += [
            {"role": "assistant", "content": plan.model_dump_json()},
            {
                "role": "user",
                "content": "Fix the plan: "
                + "; ".join(problems)
                + f". The only valid criterion ids are: {[c.id for c in rubric]}.",
            },
        ]
        plan = llm.complete("planner", messages, Plan)
        if problems := plan_problems(plan, rubric):
            raise PlannerError(f"the plan is still invalid after one fix: {'; '.join(problems)}")
    return plan
