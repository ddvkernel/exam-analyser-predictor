# Exam Paper Analyzer: Plan

## Problem
Given two questions from the question bank, decide whether they are
repeats (the same question, possibly reworded).

## Success metric
F1 score on repeat pairs, with precision and recall reported alongside.
F1 is measured on pairs within the same predicted topic.

## Baseline
The baseline is the cosine threshold method. The model must beat its F1
on the test paper to be worth keeping.

The cosine cutoff is chosen on training data only, never on the test
paper.

## Test split
Hold out FAT B2 Fall 2026 (12 questions) as the test set. None of its
questions appear in training.

Pairs with one or both questions from the test paper are used only for
testing. The test set must contain at least 10 repeat pairs; if it
doesn't, I'll note that the results are unreliable.

Current labels, counted using the topic column in the CSV:

| Set | Same-topic pairs | Labelled repeat |
|---|---|---|
| Train | 56 | 56 |
| Test | 32 | 32 |

## Open issue (fix before training)
repeat_group_id currently matches topic exactly (17 topics, 17 groups),
so every same-topic pair is labelled a repeat. A model that always says
"repeat" would score F1 = 1.0. Relabel so that a group holds only
questions asking for the same task, then recount the table above.

## Scope
BECE302L Control Systems: 56 questions from 8 papers. This is a small
dataset, so results are preliminary. More labelled papers are needed
before they can be trusted.