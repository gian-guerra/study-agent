# Prompts

One file per stage, named after it (`planner.md`, `writer.md`, …), loaded with
`study_agent.prompts.load_prompt(name, **variables)`.

```markdown
[system]
You plan research for a study brief.

[user]
Topic: $topic
Goal: $goal
```

- `[system]` and `[user]` each start a message, on their own line.
- `$name` or `${name}` inserts a variable. A missing variable is an error.
- `$$` is a literal dollar sign.
- Don't describe the JSON output format here: the LLM client adds the schema of the
  response type when the model needs it.
