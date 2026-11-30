"""Prompts live next to this file as `<name>.md`, one file per stage, so they can be read and edited
without touching code.

A prompt file has a `[system]` part and a `[user]` part, each starting on its own line.
Variables use `$name` (or `${name}`); a missing variable is an error, so a prompt can't be
sent with a hole in it. A literal dollar sign is `$$`.

    [system]
    You plan research for a study brief.

    [user]
    Topic: $topic
"""

import re
from importlib.resources import files
from pathlib import Path
from string import Template

from study_agent.llm import Message

PARTS = re.compile(r"^\[(system|user)\]\s*$", re.MULTILINE)


class PromptError(ValueError):
    pass


def load_prompt(name: str, prompts_dir: Path | None = None, **variables: object) -> list[Message]:
    source = (
        (prompts_dir / f"{name}.md")
        if prompts_dir
        else files("study_agent.prompts").joinpath(f"{name}.md")
    )
    try:
        text = source.read_text()
    except FileNotFoundError:
        raise PromptError(f"no prompt named {name!r} ({source})") from None

    pieces = PARTS.split(text)
    if pieces[0].strip():
        raise PromptError(f"prompt {name!r}: text before the first [system] or [user] line")
    messages: list[Message] = []
    for role, body in zip(pieces[1::2], pieces[2::2], strict=True):
        try:
            content = Template(body).substitute(variables).strip()
        except KeyError as e:
            raise PromptError(f"prompt {name!r} needs the variable {e.args[0]!r}") from None
        except ValueError as e:
            raise PromptError(f"prompt {name!r}: {e} (write a literal $ as $$)") from None
        messages.append({"role": role, "content": content})
    if not any(m["role"] == "user" for m in messages):
        raise PromptError(f"prompt {name!r} has no [user] part")
    return messages
