"""Hierarchical OCR/reference unit alignment services."""

from __future__ import annotations
import json
from pathlib import Path
from paper.utility.fuzzy_matching import (
    SIMILARITY_BACKEND, align_questions, matching_stage,
    monotonic_alignment, similarity,
)
from paper.dataclasses import AlignmentOperation, UnitAlignment


class MonotonicSequenceAligner:
    """Adapter to the project's shared monotonic sequence-alignment algorithm."""

    def align(self, left, right, score_fn, threshold=0.30):
        """Return matched and unmatched index triples in input order."""
        return monotonic_alignment(left, right, score_fn, min_similarity=threshold)


class AlignmentResultBuilder:
    """Centralize match scoring, exclusion policy, and report serialization."""

    def __init__(self, threshold=0.30):
        self.threshold = threshold

    def build(self, ocr, gold, method, *, parent_fallback=False, matched=True):
        score = similarity(ocr.get("text", "") if ocr else "", gold.get("text", "") if gold else "")
        operation = AlignmentOperation.MATCH.value if matched else (
            AlignmentOperation.OCR_ONLY.value if ocr else AlignmentOperation.GOLD_ONLY.value
        )
        if matched and score < self.threshold and method not in {"parent_label", "question_number_fallback"}:
            operation = AlignmentOperation.EXCLUDED_LOW_SIMILARITY.value
        unit = ocr or gold
        return UnitAlignment(
            unit_type=unit["unit_type"],
            ocr_unit_id=ocr.get("unit_id") if ocr else None,
            gold_unit_id=gold.get("unit_id") if gold else None,
            ocr_parent_id=ocr.get("parent_unit_id") if ocr else None,
            gold_parent_id=gold.get("parent_unit_id") if gold else None,
            ocr_location=ocr.get("location") if ocr else None,
            gold_location=gold.get("location") if gold else None,
            ocr_table_row_widths=ocr.get("table_row_widths") if ocr else None,
            gold_table_row_widths=gold.get("table_row_widths") if gold else None,
            ocr_label=ocr.get("label") if ocr else None,
            gold_label=gold.get("label") if gold else None,
            ocr_text=ocr.get("text") if ocr else None,
            gold_text=gold.get("text") if gold else None,
            similarity=round(score, 4),
            comparison_method=matching_stage(
                ocr.get("text", "") if ocr else "", gold.get("text", "") if gold else ""
            ) if matched else "unmatched",
            operation=operation,
            match_method=method if operation in {
                AlignmentOperation.MATCH.value,
                AlignmentOperation.EXCLUDED_LOW_SIMILARITY.value,
            } else "unmatched",
            used_parent_fallback=bool(parent_fallback and operation == AlignmentOperation.MATCH.value),
            similarity_backend=SIMILARITY_BACKEND,
            count_in_metrics=unit["unit_type"] not in {"inline_equation", "display_equation", "figure", "table", "table_cell"},
            excluded=operation != AlignmentOperation.MATCH.value,
        )


class _SequenceMatcher:
    """Shared pair-loop implementation for scoped ordered unit lists."""
    def __init__(self, sequence_aligner=None, result_builder=None):
        self.sequence_aligner = sequence_aligner or MonotonicSequenceAligner()
        self.result_builder = result_builder or AlignmentResultBuilder()

    def align(self, ocr_units, gold_units, *, method, score_fn=None,
              min_similarity=0.30, parent_fallback=False):
        score_fn = score_fn or (lambda left, right: similarity(left.get("text", ""), right.get("text", "")))
        operations = self.sequence_aligner.align(ocr_units, gold_units, score_fn, min_similarity)
        result = []
        for operation, oi, gi in operations:
            ocr = ocr_units[oi] if oi is not None else None
            gold = gold_units[gi] if gi is not None else None
            result.append(self.result_builder.build(
                ocr, gold, method, parent_fallback=parent_fallback, matched=operation == "match",
            ))
        return result


class QuestionMatcher:
    """Delegate question sequence alignment to the existing alignment backend."""
    def align(self, ocr_questions, gold_questions, min_similarity):
        return align_questions(ocr_questions, gold_questions, min_similarity=min_similarity)


class SubQuestionMatcher(_SequenceMatcher):
    """Align subquestions in order, prioritizing equal printed labels."""
    def align(self, ocr_units, gold_units, *, parent_fallback=False):
        def score(ocr, gold):
            text_score = similarity(ocr.get("text", ""), gold.get("text", ""))
            return max(text_score, 0.95 if ocr.get("label") == gold.get("label") else 0.0)

        operations = self.sequence_aligner.align(ocr_units, gold_units, score, 0.30)
        rows = []
        for operation, oi, gi in operations:
            ocr = ocr_units[oi] if oi is not None else None
            gold = gold_units[gi] if gi is not None else None
            method = "parent_fallback" if parent_fallback else (
                "parent_label" if ocr and gold and ocr.get("label") == gold.get("label") else "parent_fuzzy"
            )
            rows.append(self.result_builder.build(
                ocr, gold, method, parent_fallback=parent_fallback, matched=operation == "match",
            ))
        mapping = {row.ocr_unit_id: row.gold_unit_id for row in rows
                   if row.operation == AlignmentOperation.MATCH.value}
        return rows, mapping


class EquationMatcher(_SequenceMatcher):
    """Align equations within matched subquestions, then parent question scope."""
    def align(self, ocr_equations, gold_equations, subquestion_matches, min_similarity):
        rows, used_ocr, used_gold = [], set(), set()
        for ocr_sub_id, gold_sub_id in subquestion_matches.items():
            left = [eq for eq in ocr_equations if eq.get("parent_subquestion_id") == ocr_sub_id]
            right = [eq for eq in gold_equations if eq.get("parent_subquestion_id") == gold_sub_id]
            pairs = super().align(left, right, method="subquestion_scoped", min_similarity=min_similarity)
            rows.extend(pairs)
            used_ocr.update(row.ocr_unit_id for row in pairs if row.ocr_unit_id)
            used_gold.update(row.gold_unit_id for row in pairs if row.gold_unit_id)
        left = [eq for eq in ocr_equations if eq["unit_id"] not in used_ocr]
        right = [eq for eq in gold_equations if eq["unit_id"] not in used_gold]
        if left or right:
            fallback = any(eq.get("parent_subquestion_id") for eq in [*left, *right])
            rows.extend(super().align(
                left, right, method="parent_fallback" if fallback else "question_scope",
                min_similarity=min_similarity, parent_fallback=fallback,
            ))
        return rows


def _metric_blocks(group):
    """Return non-question, non-subquestion content units from a legacy group."""
    return [unit for unit in group["content_units"] if unit["unit_type"] not in {"question", "sub_question"}]


class BlockSimilarity:
    """Score labels, figures, table cells, and ordinary block text consistently."""
    def score(self, ocr, gold):
        same_labeled_kind = (
            ocr["unit_type"] == gold["unit_type"] and ocr.get("label") == gold.get("label")
            and ocr.get("label")
        )
        if same_labeled_kind:
            return 1.0
        if "figure" in {ocr["unit_type"], gold["unit_type"]}:
            if ocr["unit_type"] != gold["unit_type"]:
                return 0.0
            # OCR and reference image paths are source-specific. Pair figures by
            # their block position within the already matched question instead.
            return 1.0 if ocr.get("location") == gold.get("location") else 0.9
        if "table_cell" in {ocr["unit_type"], gold["unit_type"]} and ocr.get("cell_index") != gold.get("cell_index"):
            return 0.0
        return similarity(ocr.get("text", ""), gold.get("text", ""))


class ContentBlockMatcher(_SequenceMatcher):
    """Align ordered content blocks using structural labels before text similarity."""
    def __init__(self, sequence_aligner=None, result_builder=None, scorer=None):
        super().__init__(sequence_aligner, result_builder)
        self.scorer = scorer or BlockSimilarity()

    def align(self, ocr_group, gold_group, min_similarity):
        return super().align(
            _metric_blocks(ocr_group), _metric_blocks(gold_group),
            method="parent_block_sequence", score_fn=self.scorer.score,
            min_similarity=min_similarity,
        )


def _unmatched_question_units(group):
    """Flatten a question group so unmatched-parent descendants are reported."""
    if group is None:
        return []
    descendants = [unit for unit in group["content_units"]
                   if unit["unit_type"] not in {"question", "sub_question"}]
    return [group["question"], *group["sub_questions"], *group["equations"], *descendants]


class UnitAligner:
    """Orchestrate hierarchical matching over extracted unit indexes."""
    def __init__(self, questions=None, subquestions=None,
                 equations=None, blocks=None, result_builder=None):
        builder = result_builder or AlignmentResultBuilder()
        self.questions = questions or QuestionMatcher()
        self.subquestions = subquestions or SubQuestionMatcher(result_builder=builder)
        self.equations = equations or EquationMatcher(result_builder=builder)
        self.blocks = blocks or ContentBlockMatcher(result_builder=builder)
        self.results = builder

    def align(self, ocr_index, gold_index, *, min_similarity=0.35):
        """Align two serialized ``DocumentUnitIndex`` mappings."""
        ocr_questions = [dict(question, stem=question.get("text", ""),
                              _unit_id=question["unit_id"])
                        for question in ocr_index["questions"]]
        gold_questions = [dict(question, stem=question.get("text", ""),
                               _unit_id=question["unit_id"])
                          for question in gold_index["questions"]]
        question_pairs = self.questions.align(ocr_questions, gold_questions, min_similarity)
        rows = []
        for pair in question_pairs:
            oi, gi = pair["ocr_index"], pair["gold_index"]
            ocr_q = ocr_questions[oi] if oi is not None else None
            gold_q = gold_questions[gi] if gi is not None else None
            ocr_group = ocr_index["groups"].get(ocr_q["_unit_id"]) if ocr_q else None
            gold_group = gold_index["groups"].get(gold_q["_unit_id"]) if gold_q else None
            if pair["operation"] != "match":
                rows.extend(self.results.build(unit, None, "unmatched_parent", matched=False)
                            for unit in _unmatched_question_units(ocr_group))
                rows.extend(self.results.build(None, unit, "unmatched_parent", matched=False)
                            for unit in _unmatched_question_units(gold_group))
                continue
            rows.append(self.results.build(
                ocr_group["question"], gold_group["question"], pair["match_method"],
                parent_fallback=pair["used_parent_fallback"],
            ))
            sub_rows, sub_map = self.subquestions.align(
                ocr_group["sub_questions"], gold_group["sub_questions"],
                parent_fallback=pair["used_parent_fallback"],
            )
            rows.extend(sub_rows)
            rows.extend(self.equations.align(
                ocr_group["equations"], gold_group["equations"], sub_map, min_similarity,
            ))
            rows.extend(self.blocks.align(ocr_group, gold_group, min_similarity))
        return [row.to_dict() if isinstance(row, UnitAlignment) else row for row in rows]


def align_documents(ocr_document, gold_document, *, min_similarity=0.35):
    """Align two serialized unit indexes and return alignment rows."""
    return UnitAligner().align(ocr_document, gold_document, min_similarity=min_similarity)


def main(ocr_path: Path, gold_path: Path, output_path: Path,
         *, min_similarity: float = 0.35) -> Path:
    """Align two extracted unit-index JSON files and save the results as JSON."""
    ocr_source, gold_source, destination = map(Path, (ocr_path, gold_path, output_path))
    ocr_document = json.loads(ocr_source.read_text(encoding="utf-8"))
    gold_document = json.loads(gold_source.read_text(encoding="utf-8"))
    rows = align_documents(ocr_document, gold_document, min_similarity=min_similarity)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return destination
