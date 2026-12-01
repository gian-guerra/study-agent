"""The data that flows between stages, and the LangGraph state that carries it.

Every model forbids unknown fields, so an LLM response with a misspelled key fails
validation instead of silently losing data. Models for later iterations (the cheatsheet,
the run summary) are added with the stage that produces them.
"""

import re
from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


def slugify(text: str) -> str:
    """ "Operating systems: scheduling" -> "operating-systems-scheduling"."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


# --- Rubric ----------------------------------------------------------------------------------


class Criterion(Model):
    """One thing the output is judged on. Outline sections refer to it by `id`."""

    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")  # e.g. "evidence-quality"
    name: str = Field(min_length=1)
    description: str = ""
    weight: float = Field(gt=0, le=1)  # fraction of the total; a rubric's weights sum to 1
    # Optional descriptions of score levels, e.g. {"Excellent": "...", "Poor": "..."}
    levels: dict[str, str] = {}


# --- Plan ------------------------------------------------------------------------------------


class Section(Model):
    """One part of the outline, and what must be researched to write it."""

    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    title: str = Field(min_length=1)
    purpose: str  # what this section has to establish
    criteria: list[str] = Field(min_length=1)  # ids of the criteria it serves
    questions: list[str] = Field(min_length=1)  # research questions


class Plan(Model):
    requirements: list[str]  # explicit constraints: depth, length, format, what to skip
    sections: list[Section] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_section_ids(self) -> "Plan":
        ids = [s.id for s in self.sections]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate section ids: {duplicates}")
        return self

    def uncovered(self, rubric: list[Criterion]) -> list[str]:
        """Ids of the criteria that no section serves."""
        served = {c for s in self.sections for c in s.criteria}
        return [c.id for c in rubric if c.id not in served]

    def unknown_criteria(self, rubric: list[Criterion]) -> list[str]:
        """Criterion ids that sections refer to but the rubric doesn't define."""
        known = {c.id for c in rubric}
        return sorted({c for s in self.sections for c in s.criteria} - known)


# --- Evidence --------------------------------------------------------------------------------

SourceKind = Literal["library", "paper", "arxiv", "wikipedia", "web"]  # paper: peer-reviewed

# How strong a source is, for empirical topics (health, nutrition). Strongest first.
EvidenceLevel = Literal[
    "systematic-review",
    "meta-analysis",
    "rct",
    "observational",
    "primary-research",
    "textbook",
    "expert-opinion",
    "other",
]


class Source(Model):
    kind: SourceKind
    title: str = Field(min_length=1)
    authors: list[str] = []
    year: int | None = None
    url: str | None = None  # required for everything outside the library
    page: int | None = None  # library documents only

    @model_validator(mode="after")
    def _locatable(self) -> "Source":
        if self.kind != "library" and not self.url:
            raise ValueError(f"a {self.kind} source needs a url")
        return self

    def citation(self) -> str:
        """Short form for inline citations: "Silberschatz 2018, p. 12" or the title."""
        who = self.authors[0].split()[-1] if self.authors else self.title
        parts = [f"{who} {self.year}" if self.year else who]
        if self.page is not None:
            parts.append(f"p. {self.page}")
        return ", ".join(parts)

    def reference(self) -> str:
        """Full form for the reference list: who, when, what, where.

        "Silva, Chen et al. (2024). Creatine and memory. https://doi.org/10.1/abc"
        A library document is its file name and page: "nihms788078.pdf, p. 3".
        """
        if self.kind == "library":
            return self.citation()
        who = ", ".join(self.authors[:2]) + (" et al." if len(self.authors) > 2 else "")
        parts = [f"{who} ({self.year})" if who and self.year else who or str(self.year or "")]
        parts += [self.title, self.url or ""]
        return ". ".join(p.strip().rstrip(".") for p in parts if p and p.strip())


class Conflict(Model):
    """Another evidence item that contradicts this one, and how."""

    with_id: int  # the other item's evidence number
    note: str  # what each says, e.g. "a trial finds a 5% gain; a meta-analysis finds none"


class Evidence(Model):
    """One claim with the source that supports it. The only thing writers may cite."""

    id: int | None = None  # assigned by the evidence merge, so later stages can refer to it
    claim: str = Field(min_length=1)  # one fact or argument
    quote: str | None = None  # the exact supporting passage
    source: Source
    evidence_level: EvidenceLevel | None = None
    sections: list[str] = []  # ids of the outline sections it supports
    confidence: Literal["high", "medium", "low"] = "medium"
    conflicts: list[Conflict] = []  # set by the merge: sources that disagree with this one


class LibraryReport(Model):
    """What the library stage did, for the run summary."""

    questions: int = 0
    passages: int = 0  # distinct passages sent to the model
    claims: int = 0
    unverified_quotes: int = 0  # paraphrased instead of copied: kept with low confidence
    empty_questions: list[str] = []  # no passage helped


class ResearchReport(Model):
    """What the research agent did, for the run summary."""

    questions: int = 0
    steps: int = 0  # tool calls: searches and reads
    searches: int = 0
    reads: int = 0
    abstract_only: int = 0  # reads of a paper without free full text
    claims: int = 0
    unverified_quotes: int = 0
    tool_errors: int = 0
    errors: list[str] = []  # distinct error messages (at most 10), to see what went wrong
    out_of_budget: list[str] = []  # stopped by the question's budget, not by the agent
    skipped: list[str] = []  # never researched: the run's budget was spent
    empty_questions: list[str] = []  # nothing citable found


class MergeReport(Model):
    """What the evidence merge did, for the run summary."""

    before: int
    after: int  # the difference is duplicates removed
    gaps: list[str]  # ids of sections with no evidence
    sources: dict[str, dict[str, int]]  # section id -> claims per source, most first
    one_sided: list[str]  # sections where one source gives most of the claims
    conflicts: int = 0  # pairs of items from different sources that contradict each other
    stronger_kept: int = 0  # duplicates across sources where the stronger source was kept


# --- Draft -----------------------------------------------------------------------------------


class DraftSection(Model):
    id: str  # the outline section it writes
    title: str
    text: str  # Markdown body, citing evidence as [12]
    cited: list[int] = []  # evidence ids it cites
    gap: bool = False  # no evidence: the text says so instead of inventing support
    invalid_citations: list[int] = []  # cited ids it wasn't given; removed from the text


class Draft(Model):
    sections: list[DraftSection]

    def cited(self) -> list[int]:
        return sorted({n for s in self.sections for n in s.cited})


# --- Evaluation ------------------------------------------------------------------------------


class CriterionScore(Model):
    criterion: str  # Criterion.id
    score: float = Field(ge=0, le=10)
    justification: str  # quotes the part of the draft that earns the score


class Fix(Model):
    section: str  # the outline section to change
    fix: str  # a concrete change, e.g. "States X without evidence; use evidence 12"
    kind: Literal["rubric", "citation"] = "rubric"


class Evaluation(Model):
    """One round of evaluation: rubric scores, plus the citation check."""

    scores: list[CriterionScore] = Field(min_length=1)
    fixes: list[Fix] = []
    citations_checked: int = 0
    unsupported: int = 0  # cited evidence doesn't support the sentence, or contradicts it
    uncited_claims: int = 0  # factual sentences with no citation

    @property
    def citation_problems(self) -> int:
        return self.unsupported + self.uncited_claims

    def total(self, rubric: list[Criterion]) -> float:
        """Weighted score out of 100."""
        weights = {c.id: c.weight for c in rubric}
        missing = sorted(set(weights) - {s.criterion for s in self.scores})
        if missing:
            raise ValueError(f"evaluation has no score for: {missing}")
        return round(sum(weights.get(s.criterion, 0) * s.score for s in self.scores) * 10, 1)


# --- Cheatsheet ------------------------------------------------------------------------------


class Concept(Model):
    """One key concept, built up from easy to precise. Only the analogy is the model's own:
    everything else that states a fact cites evidence."""

    name: str = Field(min_length=1)
    plain: str  # the idea in everyday words
    analogy: str  # teaching help, not a claim
    definition: str  # the precise technical definition
    example: str  # a tiny concrete example
    why: str  # why it matters for the goal
    evidence: list[int] = []  # evidence numbers cited by this concept
    given: list[int] = []  # the evidence it was written from (for checks and rewrites)


class Link(Model):
    source: str  # concept name
    target: str  # concept name
    how: str  # "causes", "is measured by", "is a kind of"…


class Confusion(Model):
    confusion: str  # "Status is not power"
    because: str  # why they differ
    evidence: list[int] = []


class Term(Model):
    term: str
    definition: str


class Question(Model):
    question: str
    answer: str
    evidence: list[int] = []


class Cheatsheet(Model):
    topic: str  # the topic in one sentence
    concepts: list[Concept]
    links: list[Link] = []
    confusions: list[Confusion] = []
    glossary: list[Term] = []
    self_test: list[Question] = []
    invalid_citations: list[int] = []  # cited numbers that weren't evidence, removed

    def cited(self) -> list[int]:
        ids = [n for c in self.concepts for n in c.evidence]
        ids += [n for c in self.confusions for n in c.evidence]
        ids += [n for q in self.self_test for n in q.evidence]
        return sorted(set(ids))


class SheetFix(Model):
    """One specific fix. `target` says what gets rewritten: a concept (by name), the
    extras (links, confusions, glossary, self-test), or a section that needs a concept."""

    target: str  # "concept:<name>", "extras" or "section:<id>"
    fix: str


class SheetCheck(Model):
    """One round of checking a cheatsheet, for the fix loop and the run summary."""

    fixes: list[SheetFix] = []
    unsupported: int = 0  # definitions and examples the cited evidence doesn't support
    jargon: int = 0  # terms used before they are defined, or never defined
    recall_questions: int = 0  # self-test questions that only test recall
    uncovered: list[str] = []  # outline sections no concept draws on
    words: int = 0


# --- Brief -----------------------------------------------------------------------------------

Output = Literal["report", "cheatsheet"]


class Brief(Model):
    """What I want: the input to a run. Read from a Markdown file by `brief.load_brief`."""

    topic: str = Field(min_length=1)
    goal: str = Field(min_length=1)  # what I want to understand or be able to do
    outputs: list[Output] = Field(default=["report"], min_length=1)
    # not-trust-me-bro sources to search: "all", a list of source names, or [] for none
    library: Literal["all"] | list[str] = []
    web: bool = True  # allow the web research agent
    rubric: list[Criterion] | None = None  # None: the planner writes one
    notes: str = ""  # free text: angle, depth, what I already know, what to skip

    @model_validator(mode="after")
    def _unique_outputs(self) -> "Brief":
        if len(set(self.outputs)) != len(self.outputs):
            raise ValueError(f"outputs has duplicates: {self.outputs}")
        return self

    @property
    def slug(self) -> str:
        return slugify(self.topic)


# --- Graph state -----------------------------------------------------------------------------


class State(TypedDict, total=False):
    """What LangGraph passes between stages. Each stage fills in its own keys.

    Keys for later iterations (web evidence, styled draft, cheatsheet) are added with
    their stages.
    """

    run_id: str  # names the run's folder (runs/<run-id>/) and its checkpoint thread
    brief: Brief
    rubric: list[Criterion]
    rubric_generated: bool  # true: pause for approval before research
    plan: Plan
    library_evidence: list[Evidence]
    library_report: LibraryReport
    web_evidence: list[Evidence]  # from the research agent (papers, arXiv, the web)
    research_report: ResearchReport
    evidence: list[Evidence]  # merged and numbered
    merge_report: MergeReport  # includes the gaps: sections with no evidence
    draft: Draft
    evaluations: list[Evaluation]  # one per revision round; the last is the current one
    stop_reason: str  # why the evaluator loop stopped
    cheatsheet: Cheatsheet  # the study branch, when the brief asks for one
    cheatsheet_checks: list[SheetCheck]  # one per check round
