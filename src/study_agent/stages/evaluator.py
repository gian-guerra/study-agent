"""The evaluator loop: score the draft, check its citations, and revise what needs it.

Each round has two checks:
- **Rubric:** one call scores every criterion 0-10 with a quoted justification, and lists
  fixes that each name their section.
- **Citations:** one call per section checks every cited sentence against the evidence it
  cites (supported, partly, unsupported, contradicted) and lists factual sentences with
  no citation. The writer can't catch these: a valid evidence number can still be cited
  for something it doesn't say.

Revision rewrites only the sections that have fixes. The loop always stops: when the score
reaches the target with no citation problems, after `max_rounds` evaluations, when there
is nothing left to fix, or when a round improves neither the score nor the citation
problems.
"""

from typing import Literal

from study_agent.llm import LLM
from study_agent.prompts import load_prompt
from study_agent.stages.writer import write_section
from study_agent.state import (
    Brief,
    Criterion,
    CriterionScore,
    Draft,
    DraftSection,
    Evaluation,
    Evidence,
    Fix,
    Model,
    Plan,
)


class EvaluatorError(RuntimeError):
    pass


# --- What the model returns ------------------------------------------------------------------


class SectionFix(Model):
    section: str
    fix: str


class RubricScores(Model):
    scores: list[CriterionScore]
    fixes: list[SectionFix] = []


class CitationVerdict(Model):
    sentence: str
    cited: list[int]
    verdict: Literal["supported", "partly", "unsupported", "contradicted"]
    explanation: str = ""


class SectionCheck(Model):
    citations: list[CitationVerdict] = []
    uncited_claims: list[str] = []


# --- Rubric ----------------------------------------------------------------------------------


def _rubric_lines(rubric: list[Criterion]) -> str:
    lines = []
    for c in rubric:
        levels = "; ".join(f"{k}: {v}" for k, v in c.levels.items())
        lines.append(
            f"- {c.id} ({round(c.weight * 100)}%): {c.name}. {c.description}"
            + (f" Levels: {levels}" if levels else "")
        )
    return "\n".join(lines)


def score_report(
    brief: Brief, rubric: list[Criterion], draft: Draft, evidence: list[Evidence], llm: LLM
) -> RubricScores:
    """Scores for every criterion; fixes for sections that exist. One fix if a criterion
    is missing."""
    report = "\n\n".join(f"## [{s.id}] {s.title}\n\n{s.text}" for s in draft.sections)
    cited = set(draft.cited())
    unused = "\n".join(
        f"[{e.id}] {e.claim} (for: {', '.join(e.sections)})" for e in evidence if e.id not in cited
    )
    messages = load_prompt(
        "score",
        topic=brief.topic,
        goal=brief.goal,
        notes=brief.notes or "(none)",
        rubric=_rubric_lines(rubric),
        report=report,
        unused=unused or "(none: every item is cited)",
    )
    result = llm.complete("evaluator", messages, RubricScores)

    missing = sorted({c.id for c in rubric} - {s.criterion for s in result.scores})
    if missing:
        messages += [
            {"role": "assistant", "content": result.model_dump_json()},
            {
                "role": "user",
                "content": f"Score every criterion. Missing: {missing}. "
                f"The criterion ids are: {[c.id for c in rubric]}.",
            },
        ]
        result = llm.complete("evaluator", messages, RubricScores)
        missing = sorted({c.id for c in rubric} - {s.criterion for s in result.scores})
        if missing:
            raise EvaluatorError(f"the evaluator didn't score: {missing}")

    known = {c.id for c in rubric}
    sections = {s.id for s in draft.sections}
    return RubricScores(
        scores=[s for s in result.scores if s.criterion in known],
        fixes=[f for f in result.fixes if f.section in sections],  # drop invented sections
    )


# --- Citations -------------------------------------------------------------------------------


def check_section(section: DraftSection, evidence: list[Evidence], llm: LLM) -> SectionCheck:
    if section.gap or not section.cited:
        return SectionCheck()
    by_id = {e.id: e for e in evidence}
    lines = []
    for n in section.cited:
        e = by_id[n]
        quote = f' Quote: "{e.quote}"' if e.quote else ""
        lines.append(f"[{n}] {e.claim}.{quote}")
    messages = load_prompt(
        "check_citations", title=section.title, text=section.text, evidence="\n".join(lines)
    )
    return llm.complete("evaluator", messages, SectionCheck)


def _citation_fixes(section: str, check: SectionCheck) -> list[Fix]:
    fixes = []
    for c in check.citations:
        cited = ", ".join(map(str, c.cited))
        if c.verdict == "contradicted":
            fix = (
                f'"{c.sentence}" contradicts evidence {cited} ({c.explanation}). '
                "Correct it to say what the evidence says, or remove it."
            )
        elif c.verdict == "unsupported":
            fix = (
                f'"{c.sentence}" isn\'t supported by evidence {cited} ({c.explanation}). '
                "Cite evidence that supports it, or remove it."
            )
        else:
            continue
        fixes.append(Fix(section=section, fix=fix, kind="citation"))
    for sentence in check.uncited_claims:
        fixes.append(
            Fix(
                section=section,
                fix=f'"{sentence}" states a fact without a citation. Cite the evidence it '
                "comes from, or remove it if no evidence does.",
                kind="citation",
            )
        )
    return fixes


# --- One round -------------------------------------------------------------------------------


def evaluate(
    brief: Brief, rubric: list[Criterion], draft: Draft, evidence: list[Evidence], llm: LLM
) -> Evaluation:
    scores = score_report(brief, rubric, draft, evidence, llm)
    fixes = [Fix(section=f.section, fix=f.fix) for f in scores.fixes]
    checked = unsupported = uncited = 0
    for section in draft.sections:
        check = check_section(section, evidence, llm)
        checked += len(check.citations)
        unsupported += sum(c.verdict in ("unsupported", "contradicted") for c in check.citations)
        uncited += len(check.uncited_claims)
        fixes += _citation_fixes(section.id, check)
    return Evaluation(
        scores=scores.scores,
        fixes=fixes,
        citations_checked=checked,
        unsupported=unsupported,
        uncited_claims=uncited,
    )


def next_step(
    evaluations: list[Evaluation],
    rubric: list[Criterion],
    target: float,
    max_rounds: int,
    min_gain: float,
) -> tuple[Literal["revise", "done"], str]:
    """Whether to revise again, and why (shown in the run summary)."""
    last = evaluations[-1]
    score = last.total(rubric)
    if score >= target and not last.citation_problems:
        return "done", f"reached the target ({score:g} ≥ {target:g}) with no citation problems"
    if len(evaluations) >= max_rounds:
        rounds = "1 round" if max_rounds == 1 else f"{max_rounds} rounds"
        return "done", f"stopped after {rounds} (score {score:g})"
    if not last.fixes:
        return "done", f"nothing left to fix (score {score:g})"
    if len(evaluations) >= 2:
        before = evaluations[-2]
        gained = score - before.total(rubric)
        fewer_problems = last.citation_problems < before.citation_problems
        if gained < min_gain and not fewer_problems:
            return "done", f"diminishing returns (+{gained:g} points, no fewer citation problems)"
    return "revise", f"score {score:g}, {last.citation_problems} citation problems"


def revise(
    brief: Brief,
    plan: Plan,
    rubric: list[Criterion],
    draft: Draft,
    evidence: list[Evidence],
    evaluation: Evaluation,
    llm: LLM,
) -> Draft:
    """Rewrite only the sections that have fixes. Gaps stay gaps: no evidence, no rewrite."""
    sections = []
    for current, outline in zip(draft.sections, plan.sections, strict=True):
        fixes = [f.fix for f in evaluation.fixes if f.section == current.id]
        if not fixes or current.gap:
            sections.append(current)
            continue
        sections.append(
            write_section(
                brief, plan, rubric, outline, evidence, llm, previous=current.text, fixes=fixes
            )
        )
    return Draft(sections=sections)
