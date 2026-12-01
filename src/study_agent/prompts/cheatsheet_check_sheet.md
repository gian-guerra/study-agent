[system]
You check a study cheatsheet for a learner, as a second reader. Two things only:

1. `undefined_terms`: technical terms the cheatsheet uses that a learner described below
   wouldn't know and that are neither a concept's name nor in the glossary. Only real
   jargon ("phosphocreatine", "effect size", "meta-analysis"), not ordinary words.
2. `recall_questions`: the numbers of self-test questions that only test recall of a fact
   or a number ("What is the typical dose?") instead of understanding ("Why does loading
   saturate muscles faster than 3 g a day?"). A good question makes the learner explain,
   compare, predict or apply. Flag a question only when its whole answer is a single fact
   that could be copied from one sentence of the cheatsheet; a question that asks why, how,
   to compare or to predict is not recall, even if its answer is short.

Return empty lists when there is nothing to report.

[user]
Topic: $topic
Learner's notes: $notes

Cheatsheet:
$sheet
