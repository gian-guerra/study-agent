"""Every response model must be valid for OpenAI's strict structured outputs, which LiteLLM
turns on for OpenAI models. Local models accept more, so a bad schema only fails on a paid run.

Strict mode: every object lists all its properties as required and forbids extra ones, and
there are no free-form objects (a `dict[str, str]` field), tuples or `oneOf`.
"""

import pytest
from litellm.utils import type_to_response_format_param

from study_agent.stages.cheatsheet import (
    ConceptCheck,
    ConceptPlan,
    ConceptText,
    Extras,
    SheetReview,
)
from study_agent.stages.evaluator import RubricScores, SectionCheck
from study_agent.stages.library_rag import Extraction
from study_agent.stages.merge import Contradictions
from study_agent.stages.planner import RubricDraft
from study_agent.stages.research import Step
from study_agent.stages.writer import SectionText
from study_agent.state import Plan

RESPONSE_MODELS = [
    RubricDraft,
    Plan,
    Extraction,
    Step,
    Contradictions,
    SectionText,
    RubricScores,
    SectionCheck,
    ConceptPlan,
    ConceptText,
    Extras,
    ConceptCheck,
    SheetReview,
]


def strict_problems(node, path: str = "$") -> list[str]:
    problems = []
    if isinstance(node, dict):
        if node.get("type") == "object" or "properties" in node:
            properties = set(node.get("properties", {}))
            if not properties and node.get("additionalProperties") not in (None, False):
                problems.append(f"{path}: free-form object (a dict field?)")
            elif node.get("additionalProperties") is not False:
                problems.append(f"{path}: allows extra properties")
            elif set(node.get("required", [])) != properties:
                problems.append(f"{path}: not every property is required")
        problems += [f"{path}: uses {k}" for k in ("prefixItems", "oneOf") if k in node]
        for key, value in node.items():
            problems += strict_problems(value, f"{path}.{key}")
    elif isinstance(node, list):
        for n, value in enumerate(node):
            problems += strict_problems(value, f"{path}[{n}]")
    return problems


@pytest.mark.parametrize("model", RESPONSE_MODELS, ids=lambda m: m.__name__)
def test_response_models_fit_openai_strict_mode(model):
    schema = type_to_response_format_param(model)["json_schema"]["schema"]
    assert strict_problems(schema) == []


def test_the_check_catches_a_dict_field():
    from pydantic import BaseModel, ConfigDict

    class Bad(BaseModel):
        model_config = ConfigDict(extra="forbid")
        levels: dict[str, str] = {}

    schema = type_to_response_format_param(Bad)["json_schema"]["schema"]
    assert strict_problems(schema) == ["$.properties.levels: free-form object (a dict field?)"]
