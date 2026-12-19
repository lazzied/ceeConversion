# OCR correction review data

`paper/output/5_error_detection/training_samples.jsonl` is a review queue, not
a labeled training set. Every row starts with `review_status: "pending"` and
an empty `labels` list. Review and label rows before using them for training.

Text correction rows have the same model-facing shape:

```json
{"input":"OCR text","target":"reference text","labels":[]}
```

`input` preserves the OCR unit's spacing and markup. `target` is the reference
text for supervised correction. At inference, provide only `input`; never pass
`target` or other reference-derived fields to the model. `candidate_kind`,
`annotation`, and `provenance` are review metadata, not model input. Keep
`provenance` when reviewing so errors can be traced to their source units.

Text correction rows contain paired, nonempty sentences from question stems,
sub-questions, statements, and prose blocks. Choices and tables are written to
`fragment_candidates.jsonl` and `table_candidates.jsonl`; structure findings
go to `structure_candidates.jsonl`. Pairs with a missing side, low alignment
confidence, or different sentence counts go to `questionable_alignments.jsonl`
for inspection and are excluded from text correction rows.

Inline and display equations are matched as equation units and reported by the
math evaluator with OCR/reference unit IDs. Extracted equations are not emitted
as separate text samples.

Regenerate with `python -m paper.pipeline`. The current repository contains one
exam, so its samples are useful for debugging and annotation review but cannot
support a meaningful train/test split. Add more exams and split by exam before
measuring generalization.
