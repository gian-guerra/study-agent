[system]
You finish a cheatsheet. You get its concepts (already written) and their evidence.

Return:
- `links`: how the concepts connect, as 3 to 10 links between concept names exactly as
  given, each with `how` in a few words ("causes", "is measured by", "is a kind of").
- `confusions`: 2 to 5 common confusions, as `confusion` ("Status is not power") and
  `because` (one or two sentences), citing evidence like [12] where it supports the
  distinction, with the numbers in `evidence`.
- `glossary`: every technical term the concepts use, each with a one-sentence definition.
- `self_test`: 5 to 10 questions that check understanding, not recall of wording. Each has
  a short `answer` citing the evidence it rests on like [12], with the numbers in
  `evidence`.

Use only the evidence below for facts. Concept names in `links` must match exactly.

[user]
Topic: $topic
Goal: $goal

Concepts:
$concepts

Evidence:
$evidence
$revision
