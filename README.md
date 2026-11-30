# study-agent

A study and research agent. Give it a **brief** (a topic, what you want to understand,
and optionally a rubric) and it produces:

- a **cited report**, checked against the rubric, and
- a **cheatsheet** that is easy to absorb: plain explanations first, then precise
  definitions, a glossary, self-test questions, and Anki cards for spaced review.

It researches your own library through
[not-trust-me-bro](https://github.com/gian-guerra/not-trust-me-bro) and the web
(arXiv, Wikipedia, web search), and every claim cites its source.

## How it works

```
Brief ──► Planner ──► (rubric approval) ──► Library RAG ─┐
                                        └─► Web research ┴─► Evidence merge
                                                                │
                                   ┌────────────────────────────┴───────┐
                          Writer ⇄ Evaluator ──► Report        Cheatsheet ⇄ Check
                                                               ──► Markdown + Anki
```

The full design is in [PLAN.md](PLAN.md).

## Status

🚧 Planning. Next milestone: cheatsheets from the local library (`sa cheatsheet`).

## License

MIT
