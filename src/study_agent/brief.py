"""Read a brief: YAML front matter for the settings, the Markdown body for free-text notes.

    ---
    topic: Creatine supplementation
    goal: Understand how it works, how strong the evidence is, and how to dose it
    outputs: [report, cheatsheet]   # default: [report]
    library: []                     # not-trust-me-bro sources: "all", a list, or [] for none
    web: true                       # default: true
    rubric: creatine.rubric.md      # optional, relative to this file; generated if missing
    ---
    Angle, depth, what I already know, what to skip.

Errors name the file and every invalid field, so a typo is easy to find.
"""

from pathlib import Path

import frontmatter
import yaml
from pydantic import ValidationError

from study_agent.rubric import RubricError, load_rubric
from study_agent.state import Brief


class BriefError(ValueError):
    pass


def load_brief(path: Path) -> Brief:
    try:
        post = frontmatter.load(path)
    except OSError as e:
        raise BriefError(f"can't read brief {path}: {e.strerror}") from None
    except yaml.YAMLError as e:
        raise BriefError(f"{path}: invalid front matter: {e}") from None

    fields = dict(post.metadata)
    if not fields:
        raise BriefError(f"{path}: no front matter; start the file with a --- block")
    if "notes" in fields:
        raise BriefError(f"{path}: write notes in the body, below the front matter")

    rubric = fields.pop("rubric", None)
    if rubric is not None:
        if not isinstance(rubric, str):
            raise BriefError(f"{path}: rubric must be a file name, e.g. rubric: my.rubric.md")
        rubric_path = path.parent / rubric
        if not rubric_path.is_file():
            raise BriefError(f"{path}: rubric file not found: {rubric_path}")
        try:
            fields["rubric"] = load_rubric(rubric_path)
        except RubricError as e:
            raise BriefError(str(e)) from None

    try:
        return Brief(**fields, notes=post.content.strip())
    except ValidationError as e:
        problems = "\n".join(
            f"  {'.'.join(map(str, err['loc'])) or 'brief'}: {err['msg']}" for err in e.errors()
        )
        raise BriefError(f"{path}: invalid brief\n{problems}") from None
