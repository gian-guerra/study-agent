import pytest

from study_agent.llm import FakeLLM
from study_agent.stages.evaluator import (
    EvaluatorError,
    check_section,
    evaluate,
    next_step,
    revise,
    score_report,
)
from study_agent.state import (
    Brief,
    Criterion,
    Draft,
    DraftSection,
    Evaluation,
    Evidence,
    Fix,
    Plan,
    Source,
)

BRIEF = Brief(topic="Status", goal="Why people defer")
RUBRIC = [
    Criterion(id="mechanisms", name="Mechanisms", weight=0.5, levels={"Excellent": "names each"}),
    Criterion(id="power", name="Power", weight=0.5),
]
PLAN = Plan(
    requirements=[],
    sections=[
        {"id": sid, "title": sid.title(), "purpose": "p", "criteria": [c], "questions": ["q?"]}
        for sid, c in [("why", "mechanisms"), ("power", "power"), ("history", "power")]
    ],
)
EVIDENCE = [
    Evidence(
        id=n,
        claim=f"claim {n}",
        quote=f"quote {n}",
        sections=[sid],
        source=Source(kind="library", title="h.pdf", page=n),
    )
    for n, sid in [(1, "why"), (2, "power"), (3, "power")]
]
DRAFT = Draft(
    sections=[
        DraftSection(id="why", title="Why", text="People defer [1].", cited=[1]),
        DraftSection(id="power", title="Power", text="Power is control [2].", cited=[2]),
        DraftSection(id="history", title="History", text="[GAP: ...]", gap=True),
    ]
)


def scores(mechanisms: float, power: float, fixes=()) -> dict:
    return {
        "scores": [
            {"criterion": "mechanisms", "score": mechanisms, "justification": "j"},
            {"criterion": "power", "score": power, "justification": "j"},
        ],
        "fixes": [{"section": s, "fix": f} for s, f in fixes],
    }


SUPPORTED = {"citations": [{"sentence": "s", "cited": [1], "verdict": "supported"}]}


# --- rubric ----------------------------------------------------------------------------------


def test_score_prompt_has_rubric_levels_section_ids_and_only_unused_evidence():
    llm = FakeLLM({"evaluator": [scores(7, 8, [("why", "Add prestige"), ("nope", "x")])]})
    result = score_report(BRIEF, RUBRIC, DRAFT, EVIDENCE, llm)
    prompt = llm.calls[0].messages[-1]["content"]
    assert "Excellent: names each" in prompt
    assert "## [why] Why" in prompt
    assert "[3] claim 3 (for: power)" in prompt and "[1] claim 1" not in prompt
    assert [f.section for f in result.fixes] == ["why"]  # invented section dropped


def test_a_missing_criterion_gets_one_fix_then_fails():
    one = {"scores": [{"criterion": "mechanisms", "score": 5, "justification": "j"}]}
    llm = FakeLLM({"evaluator": [one, scores(5, 6)]})
    assert len(score_report(BRIEF, RUBRIC, DRAFT, EVIDENCE, llm).scores) == 2
    with pytest.raises(EvaluatorError, match="power"):
        score_report(BRIEF, RUBRIC, DRAFT, EVIDENCE, FakeLLM({"evaluator": [one, one]}))


# --- citations -------------------------------------------------------------------------------


def test_citation_check_sees_only_the_evidence_the_section_cites():
    llm = FakeLLM({"evaluator": [SUPPORTED]})
    check_section(DRAFT.sections[1], EVIDENCE, llm)
    prompt = llm.calls[0].messages[-1]["content"]
    assert '[2] claim 2. Quote: "quote 2"' in prompt and "[3]" not in prompt


def test_gaps_and_uncited_sections_are_not_checked():
    llm = FakeLLM({})
    check_section(DRAFT.sections[2], EVIDENCE, llm)
    check_section(DraftSection(id="x", title="X", text="No citations."), EVIDENCE, llm)
    assert llm.calls == []


def test_evaluate_turns_bad_citations_and_uncited_claims_into_section_fixes():
    llm = FakeLLM(
        {
            "evaluator": [
                scores(6, 6, [("why", "Explain prestige")]),
                {
                    "citations": [
                        {"sentence": "People defer", "cited": [1], "verdict": "supported"},
                        {
                            "sentence": "Always",
                            "cited": [1],
                            "verdict": "partly",
                            "explanation": "e",
                        },
                    ]
                },
                {
                    "citations": [
                        {
                            "sentence": "Power is control",
                            "cited": [2],
                            "verdict": "contradicted",
                            "explanation": "says the opposite",
                        }
                    ],
                    "uncited_claims": ["Kings rule"],
                },
            ]
        }
    )
    e = evaluate(BRIEF, RUBRIC, DRAFT, EVIDENCE, llm)
    assert e.total(RUBRIC) == 60
    assert (e.citations_checked, e.unsupported, e.uncited_claims) == (3, 1, 1)
    power = [f for f in e.fixes if f.section == "power"]
    assert all(f.kind == "citation" for f in power) and len(power) == 2
    assert "contradicts evidence 2 (says the opposite)" in power[0].fix
    assert '"Kings rule" states a fact without a citation' in power[1].fix
    assert [f.kind for f in e.fixes if f.section == "why"] == ["rubric"]  # "partly" is ok


# --- when to stop ----------------------------------------------------------------------------


def ev(score: float, problems: int = 0, fixes: int = 1) -> Evaluation:
    return Evaluation(
        scores=[{"criterion": c.id, "score": score / 10, "justification": "j"} for c in RUBRIC],
        unsupported=problems,
        fixes=[Fix(section="why", fix="f")] * fixes,
    )


@pytest.mark.parametrize(
    ("rounds", "step", "reason"),
    [
        ([ev(85)], "done", "reached the target"),
        ([ev(85, problems=1)], "revise", "1 citation problems"),  # a good score isn't enough
        ([ev(60)], "revise", "score 60"),
        ([ev(60), ev(65), ev(70)], "done", "after 3 rounds"),
        ([ev(60, fixes=0)], "done", "nothing left to fix"),
        ([ev(60), ev(61)], "done", "diminishing returns"),
        ([ev(60, problems=3), ev(61, problems=1)], "revise", "score 61"),  # fewer problems
    ],
)
def test_next_step(rounds, step, reason):
    result, why = next_step(rounds, RUBRIC, target=80, max_rounds=3, min_gain=2)
    assert result == step and reason in why


# --- revision --------------------------------------------------------------------------------


def test_revise_rewrites_only_sections_with_fixes_and_never_gaps():
    evaluation = Evaluation(
        scores=ev(60).scores,
        fixes=[Fix(section="power", fix="Use evidence 3"), Fix(section="history", fix="x")],
    )
    llm = FakeLLM({"writer": [{"text": "Power is control [2][3]."}]})
    new = revise(BRIEF, PLAN, RUBRIC, DRAFT, EVIDENCE, evaluation, llm)
    assert new.sections[0] == DRAFT.sections[0]  # no fixes: untouched
    assert new.sections[1].cited == [2, 3]
    assert new.sections[2].gap  # no evidence to fix it with
    prompt = llm.calls[0].messages[-1]["content"]
    assert "- Use evidence 3" in prompt and "Power is control [2]." in prompt
