"""The run summary: what each stage did, in one Markdown page.

The CLI prints it and saves it as `runs/<run-id>/summary.md`, so comparing two runs (local
against paid models, before and after a prompt change) means opening two files.
"""

from study_agent.llm import Usage
from study_agent.state import State


def render_summary(state: State, usage: Usage, origin: str = "") -> str:
    brief = state["brief"]
    lines = [f"# Run {state['run_id']}", "", f"**{brief.topic}**: {brief.goal}"]
    if origin:
        lines += ["", origin]
    lines += _evidence(state) + _sections(state) + _evaluations(state) + _cheatsheet(state)
    lines += _usage(usage)
    return "\n".join(lines) + "\n"


def _evidence(state: State) -> list[str]:
    library, merge = state.get("library_report"), state.get("merge_report")
    if not merge:
        return []
    lines = ["", "## Evidence", ""]
    if library and library.questions:
        lines.append(
            f"- Library: {library.claims} claims from {library.passages} passages "
            f"for {library.questions} questions."
        )
        if library.unverified_quotes:
            lines.append(
                f"- {library.unverified_quotes} quotes didn't match their passage: kept as "
                "low-confidence claims without a quote."
            )
        if library.empty_questions:
            lines.append(f"- {len(library.empty_questions)} questions found nothing useful.")
    research = state.get("research_report")
    if research and research.questions:
        lines.append(
            f"- Research: {research.claims} claims for {research.questions} questions, from "
            f"{research.searches} searches and {research.reads} reads "
            f"({research.abstract_only} abstract only)."
        )
        if research.unverified_quotes:
            lines.append(
                f"- {research.unverified_quotes} research quotes didn't match what was read: "
                "kept as low-confidence claims without a quote."
            )
        if research.tool_errors:
            lines.append(f"- {research.tool_errors} tool calls failed (the agent tried again):")
            lines += [f"  - {e}" for e in research.errors[:5]]
        if research.out_of_budget:
            lines.append(
                f"- {len(research.out_of_budget)} questions hit their step budget before the "
                "agent was done."
            )
        if research.skipped:
            lines.append(
                f"- ⚠ {len(research.skipped)} questions were never researched: the run's budget "
                "(SA_RESEARCH_MAX_STEPS) was spent."
            )
        if research.empty_questions:
            lines.append(f"- {len(research.empty_questions)} questions found no citable evidence.")
    lines.append(f"- Merged: {merge.after} claims ({merge.before - merge.after} duplicates).")
    if merge.stronger_kept:
        lines.append(
            f"- {merge.stronger_kept} duplicates came from another source: the stronger one "
            "was kept."
        )
    if merge.conflicts:
        lines.append(
            f"- {merge.conflicts} conflicts between sources, flagged for the writer to discuss "
            "(see evidence.json)."
        )
    if merge.one_sided:
        lines.append(f"- One-sided (one source gives most claims): {', '.join(merge.one_sided)}.")
    return lines


def _sections(state: State) -> list[str]:
    draft = state.get("draft")
    if not draft:
        return []
    merge = state.get("merge_report")
    lines = [
        "",
        "## Sections",
        "",
        "| Section | Words | Cites | Sources | Notes |",
        "|---|---|---|---|---|",
    ]
    for s in draft.sections:
        counts = merge.sources.get(s.id, {}) if merge else {}
        sources = ", ".join(f"{_short(name)} {n}" for name, n in list(counts.items())[:2])
        if s.gap:
            lines.append(f"| {s.title} | | | | gap: no evidence |")
            continue
        notes = []
        if merge and s.id in merge.one_sided:
            notes.append("one-sided")
        if s.invalid_citations:
            notes.append(f"removed invalid citations {s.invalid_citations}")
        words = len(s.text.split())
        lines.append(f"| {s.title} | {words} | {len(s.cited)} | {sources} | {'; '.join(notes)} |")
    return lines


def _evaluations(state: State) -> list[str]:
    evaluations = state.get("evaluations")
    if not evaluations:
        return []
    rubric = state["rubric"]
    lines = [
        "",
        "## Evaluation",
        "",
        "| Round | Score | Citations checked | Unsupported | Uncited claims | Fixes |",
        "|---|---|---|---|---|---|",
    ]
    for n, e in enumerate(evaluations, 1):
        lines.append(
            f"| {n} | {e.total(rubric):g} | {e.citations_checked} | {e.unsupported} "
            f"| {e.uncited_claims} | {len(e.fixes)} |"
        )
    if state.get("stop_reason"):
        lines += ["", f"Stopped: {state['stop_reason']}."]
    names = {c.id: c.name for c in rubric}
    lines += ["", "Last round, per criterion:", ""]
    lines += [
        f"- {names.get(s.criterion, s.criterion)}: {s.score:g}/10" for s in evaluations[-1].scores
    ]
    return lines


def _cheatsheet(state: State) -> list[str]:
    sheet = state.get("cheatsheet")
    if not sheet:
        return []
    lines = [
        "",
        "## Cheatsheet",
        "",
        f"- {len(sheet.concepts)} concepts, {len(sheet.links)} links, "
        f"{len(sheet.confusions)} confusions, {len(sheet.glossary)} glossary terms, "
        f"{len(sheet.self_test)} self-test questions; cites {len(sheet.cited())} evidence items.",
    ]
    uncited = [c.name for c in sheet.concepts if not c.evidence]
    if uncited:
        lines.append(f"- ⚠ Concepts without a citation: {', '.join(uncited)}.")
    if sheet.invalid_citations:
        lines.append(f"- Removed citations to evidence it wasn't given: {sheet.invalid_citations}.")
    checks = state.get("cheatsheet_checks") or []
    if checks:
        lines += [
            "",
            "| Check | Unsupported | Jargon | Recall questions | Uncovered | Words | Fixes |",
            "|---|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {n} | {c.unsupported} | {c.jargon} | {c.recall_questions} "
            f"| {len(c.uncovered)} | {c.words} | {len(c.fixes)} |"
            for n, c in enumerate(checks, 1)
        ]
        if checks[-1].fixes:
            lines += ["", "Still open after the last round:", ""]
            lines += [f"- {f.fix}" for f in checks[-1].fixes[:8]]
    return lines


def _usage(usage: Usage) -> list[str]:
    if not usage.calls:
        return []
    models: dict[str, set[str]] = {}
    for c in usage.calls:
        models.setdefault(c.role, set()).add(c.model)
    lines = [
        "",
        "## Model usage (this command)",
        "",
        "| Role | Model | Calls | Tokens | Time | Cost |",
        "|---|---|---|---|---|---|",
    ]
    unpriced = False
    for role, u in usage.by_role().items():
        unpriced |= bool(u.unpriced_calls)
        cost = "unpriced" if u.unpriced_calls else f"${u.cost:.4f}"
        lines.append(
            f"| {role} | {', '.join(sorted(models[role]))} | {u.calls} "
            f"| {u.input_tokens + u.output_tokens:,} | {u.seconds:.0f}s | {cost} |"
        )
    seconds = sum(c.seconds for c in usage.calls)
    total = f"${usage.cost:.4f}" + (" + unpriced calls" if unpriced else "")
    lines += ["", f"Total: {len(usage.calls)} calls, {seconds:.0f}s of model time, {total}."]
    return lines


def _short(title: str, limit: int = 40) -> str:
    return title if len(title) <= limit else title[: limit - 1].rstrip() + "…"


def run_metrics(state: State, usage: Usage) -> dict[str, float]:
    """The run's headline numbers, for LangSmith feedback: one value per key, so runs can be
    compared and charted there. Stages that didn't run leave their keys out."""
    metrics: dict[str, float] = {
        "cost_usd": round(usage.cost, 4),
        "model_calls": len(usage.calls),
        "model_seconds": round(sum(c.seconds for c in usage.calls), 1),
    }
    if evidence := state.get("evidence"):
        metrics["evidence_claims"] = len(evidence)
    if research := state.get("research_report"):
        metrics |= {
            "research_searches": research.searches,
            "research_reads": research.reads,
            "research_tool_errors": research.tool_errors,
        }
    if evaluations := state.get("evaluations"):
        last = evaluations[-1]
        metrics |= {
            "rubric_score": round(sum(s.score for s in last.scores) / len(last.scores), 2),
            "citation_problems": last.citation_problems,
            "revision_rounds": len(evaluations),
        }
    if checks := state.get("cheatsheet_checks"):
        metrics["cheatsheet_open_fixes"] = len(checks[-1].fixes)
        metrics["cheatsheet_words"] = checks[-1].words
    return metrics
