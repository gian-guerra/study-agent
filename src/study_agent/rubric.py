"""Rubrics as Markdown files that are easy to write and edit by hand.

    # Rubric                                  <- optional; text before the first ## is ignored

    ## Scheduling algorithms (40%)            <- one criterion; the weight is optional
    Explains FCFS, SJF and round robin, with the trade-offs between them.

    - Excellent: compares all three on waiting time and fairness, with an example
    - Poor: lists the names only

Weights are percentages. Give them for every criterion or for none (then all criteria weigh
the same). `render_rubric` writes the same format back, so a generated rubric can be edited
and read again (the approval pause, PER-22).
"""

import re
from pathlib import Path

from study_agent.state import Criterion, slugify

HEADING = re.compile(r"^##\s+(?P<name>.+?)\s*(?:\((?P<weight>\d+(?:\.\d+)?)\s*%\))?\s*$")
LEVEL = re.compile(r"^[-*]\s+(?P<level>[^:]{1,40}):\s*(?P<text>.+)$")


class RubricError(ValueError):
    pass


def parse_rubric(text: str) -> list[Criterion]:
    blocks: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if heading := HEADING.match(line):
            weight = heading["weight"]
            blocks.append(
                {
                    "name": heading["name"],
                    "weight": float(weight) if weight else None,
                    "description": [],
                    "levels": {},
                }
            )
        elif not blocks or not line or line.startswith("#"):
            continue  # title and intro before the first criterion, blank lines
        elif level := LEVEL.match(line):
            blocks[-1]["levels"][level["level"].strip()] = level["text"].strip()
        else:
            blocks[-1]["description"].append(line)

    if not blocks:
        raise RubricError("no criteria found: each criterion starts with a '## Name' heading")

    weights = [b["weight"] for b in blocks]
    if all(w is None for w in weights):
        weights = [1.0] * len(blocks)
    elif any(w is None for w in weights):
        missing = [b["name"] for b in blocks if b["weight"] is None]
        raise RubricError(f"give a weight to every criterion or to none; missing: {missing}")
    elif abs(sum(weights) - 100) > 0.5:
        raise RubricError(f"weights add up to {sum(weights):g}%, not 100%")

    total = sum(weights)
    criteria = [
        Criterion(
            id=slugify(b["name"]),
            name=b["name"],
            description=" ".join(b["description"]),
            weight=w / total,
            levels=b["levels"],
        )
        for b, w in zip(blocks, weights, strict=True)
    ]
    ids = [c.id for c in criteria]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise RubricError(f"two criteria have the same name: {duplicates}")
    return criteria


def load_rubric(path: Path) -> list[Criterion]:
    try:
        return parse_rubric(path.read_text())
    except RubricError as e:
        raise RubricError(f"{path}: {e}") from None


def render_rubric(criteria: list[Criterion], title: str = "Rubric") -> str:
    parts = [f"# {title}\n"]
    for c in criteria:
        parts.append(f"## {c.name} ({round(c.weight * 100, 1):g}%)\n")
        if c.description:
            parts.append(f"{c.description}\n")
        if c.levels:
            parts.append("\n".join(f"- {level}: {text}" for level, text in c.levels.items()))
            parts.append("")
    return "\n".join(parts)
