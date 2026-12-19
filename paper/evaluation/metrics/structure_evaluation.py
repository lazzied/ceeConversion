"""Unit alignment and document-structure scoring APIs."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from paper.unit_extraction import flatten_questions, unit_lookup
from paper.evaluation.comparison.unit_comparison import ExcludedUnitSummary


class AlignmentMetrics:
    """Measure unit coverage, question numbering, reading order, and audit quality."""

    def coverage(self, rows):
        """Return unit-level precision, recall, F1, and established aliases."""
        eligible = [row for row in rows if row.get("unit_type") != "table_cell"]
        ocr_units = sum(bool(row.get("ocr_unit_id")) for row in eligible)
        reference_units = sum(bool(row.get("gold_unit_id")) for row in eligible)
        true_positives = sum(
            row.get("operation") == "match" and not row.get("excluded")
            for row in eligible
        )
        excluded = sum(row.get("operation") == "excluded_low_similarity" for row in eligible)
        unmatched = sum(
            row.get("operation") not in {"match", "excluded_low_similarity"}
            for row in eligible
        )
        precision = true_positives / ocr_units if ocr_units else None
        recall = true_positives / reference_units if reference_units else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall
            else None
        )
        rounded = lambda value: round(value, 6) if value is not None else None
        return {
            "definition": "Structural units include questions, subquestions, display equations, figures, tables, and non-cell content blocks.",
            "matched_pairs": true_positives,
            "unmatched_or_excluded_rows": unmatched,
            "excluded_low_similarity_pairs": excluded,
            "ocr_only_units": sum(row.get("operation") == "ocr_only" for row in eligible),
            "reference_only_units": sum(row.get("operation") == "gold_only" for row in eligible),
            "unmatched_row_fraction": round(unmatched / len(eligible), 6) if eligible else None,
            "ocr_units": ocr_units,
            "reference_units": reference_units,
            "true_positives": true_positives,
            "false_positives": ocr_units - true_positives,
            "false_negatives": reference_units - true_positives,
            "precision": rounded(precision),
            "recall": rounded(recall),
            "f1": rounded(f1),
            "ocr_coverage": rounded(precision),
            "reference_coverage": rounded(recall),
            "combined_coverage": rounded(f1),
        }

    @staticmethod
    def question_accuracy(rows, ocr_units, reference_units):
        """Return the share of reference questions whose OCR number is correct."""
        questions = [unit for unit in reference_units.values() if unit.get("unit_type") == "question"]
        correct = 0
        for row in rows:
            if row.get("unit_type") != "question" or row.get("operation") not in {"match", "excluded_low_similarity"}:
                continue
            ocr = ocr_units.get(row.get("ocr_unit_id")) or {}
            reference = reference_units.get(row.get("gold_unit_id")) or {}
            if ocr.get("number") is not None and ocr.get("number") == reference.get("number"):
                correct += 1
        return {
            "correctly_numbered_questions": correct,
            "reference_questions": len(questions),
            "accuracy": round(correct / len(questions), 6) if questions else None,
        }

    @staticmethod
    def reading_order(rows, reference_document):
        """Measure matched reference blocks retained in their relative order.

        This uses the already aligned rows and their block locations, so it
        does not run a second matching pass.
        """
        reference_counts = {
            q["_unit_id"]: len(q.get("blocks", []))
            for q in flatten_questions(reference_document)
        }
        positions_by_question = defaultdict(set)
        for row in rows:
            if row.get("operation") != "match" or row.get("excluded"):
                continue
            ocr_location = row.get("ocr_location") or ""
            gold_location = row.get("gold_location") or ""
            if not ocr_location.startswith("block[") or not gold_location.startswith("block["):
                continue
            try:
                ocr_index = int(ocr_location[6:ocr_location.index("]")])
                gold_index = int(gold_location[6:gold_location.index("]")])
            except (ValueError, IndexError):
                continue
            unit_id = row.get("gold_unit_id") or ""
            question_id = ".".join(unit_id.split(".")[:2])
            positions_by_question[question_id].add((ocr_index, gold_index))

        in_order, matched_questions = 0, 0
        for positions in positions_by_question.values():
            by_ocr_index = defaultdict(set)
            for ocr_index, reference_index in positions:
                by_ocr_index[ocr_index].add(reference_index)
            if by_ocr_index:
                matched_questions += 1
            lengths_by_last_reference = {}
            for ocr_index in sorted(by_ocr_index):
                previous = dict(lengths_by_last_reference)
                for reference_index in by_ocr_index[ocr_index]:
                    length = max(
                        (n for prior, n in previous.items() if prior < reference_index),
                        default=0,
                    ) + 1
                    lengths_by_last_reference[reference_index] = max(
                        lengths_by_last_reference.get(reference_index, 0), length
                    )
            in_order += max(lengths_by_last_reference.values(), default=0)
        reference_total = sum(reference_counts.values())
        return {
            "method": "share of reference blocks matched to OCR blocks in the same relative order; longest increasing subsequence within each question",
            "matched_questions_with_blocks": matched_questions,
            "reference_blocks": reference_total,
            "in_order_reference_blocks": in_order,
            "accuracy_proxy": round(in_order / reference_total, 6) if reference_total else None,
        }

    @staticmethod
    def human_review(audit_rows):
        """Summarize human alignment labels as precision and recall."""
        reviewed = [
            row for row in audit_rows
            if row.get("alignment_review_label") and not row.get("alignment_review_stale")
        ]
        counts = Counter(row.get("alignment_review_label") for row in reviewed)
        true_positive = counts["correct_match"]
        false_positive = counts["incorrect_match"]
        false_negative = counts["missed_match"]
        predicted_matches = true_positive + false_positive
        return {
            "labels": dict(sorted(counts.items())),
            "sampled_rows": len(audit_rows),
            "reviewed_rows": sum(counts.values()),
            "stale_annotated_rows": sum(
                bool(row.get("alignment_review_label")) and bool(row.get("alignment_review_stale"))
                for row in audit_rows
            ),
            "alignment_precision": round(true_positive / predicted_matches, 6) if predicted_matches else None,
            "alignment_recall": round(true_positive / (true_positive + false_negative), 6) if true_positive + false_negative else None,
            "reviewed_matched_rows": predicted_matches,
            "reviewed_unmatched_rows": false_negative + counts["no_counterpart"],
            "guidance": "If both unit IDs are present, choose correct_match or incorrect_match. If only one side exists, choose missed_match when its counterpart exists elsewhere, otherwise no_counterpart. Leave unreviewed rows blank.",
        }

    @staticmethod
    def excluded_fraction(rows):
        """Report excluded sides using the shared unit-side summary."""
        summary = ExcludedUnitSummary.from_rows(rows)
        return {
            "excluded_side_units": summary.excluded_unit_count,
            "total_side_units": summary.total_side_unit_count,
            "fraction": summary.fraction,
        }


class StructuralMetrics:
    """Combine alignment, layout findings, and equation-presence metrics."""

    def __init__(self, alignment=None):
        self.alignment = alignment or AlignmentMetrics()

    def evaluate(self, rows, ocr_units, reference_units, reading_order, *,
                 structure_report=None, math_report=None, taxonomy_report=None,
                 document_name="document"):
        """Return missing/extra counts, structural error rate, and equation precision/recall."""
        coverage = self.alignment.coverage(rows)
        by_type = defaultdict(Counter)
        for row in rows:
            kind = row.get("unit_type", "unknown")
            if kind in {"table_cell", "display_equation"}:
                continue
            operation = row.get("operation")
            if operation == "excluded_low_similarity":
                by_type[kind]["missing"] += 1
                by_type[kind]["extra"] += 1
            elif operation == "gold_only":
                by_type[kind]["missing"] += 1
            elif operation == "ocr_only":
                by_type[kind]["extra"] += 1

        math_counts = (math_report or {}).get("counts", {})
        equation_missing = math_counts.get("missing_equation", 0)
        equation_extra = math_counts.get("extra_equation", 0)
        by_type["equations"]["missing"] = equation_missing
        by_type["equations"]["extra"] = equation_extra
        block_kinds = set(by_type) - {"question", "sub_question", "table", "figure", "equations"}
        by_type["blocks"]["missing"] = sum(by_type[kind]["missing"] for kind in block_kinds)
        by_type["blocks"]["extra"] = sum(by_type[kind]["extra"] for kind in block_kinds)

        structure_errors = (structure_report or {}).get("error_counts", {})
        if structure_report:
            by_type["blocks"]["missing"] = max(by_type["blocks"]["missing"], structure_errors.get("block_missing_in_ocr", 0))
            by_type["blocks"]["extra"] = max(by_type["blocks"]["extra"], structure_errors.get("extra_block_in_ocr", 0))
            by_type["table"]["missing"] = max(
                by_type["table"]["missing"],
                structure_errors.get("table_missing_in_ocr", 0) + structure_errors.get("table_not_rendered", 0),
            )
            by_type["table"]["extra"] = max(by_type["table"]["extra"], structure_errors.get("unexpected_table", 0))
            by_type["figure"]["missing"] = max(
                by_type["figure"]["missing"],
                structure_errors.get("figure_missing_in_ocr", 0) + structure_errors.get("figure_missing_or_misrendered", 0),
            )
            by_type["figure"]["extra"] = max(by_type["figure"]["extra"], structure_errors.get("unexpected_figure", 0))

        error_total = sum(structure_errors.values()) + equation_missing + equation_extra
        inline_reference_equations = sum(
            record.get("equation_type") == "inline_equation"
            and record.get("status") != "extra_equation"
            for record in (math_report or {}).get("equations", [])
        )
        reference_total = coverage["reference_units"] + inline_reference_equations
        question_accuracy = self.alignment.question_accuracy(rows, ocr_units, reference_units)
        equation_pairs = sum(math_counts.get(key, 0) for key in (
            "matched", "expression_error", "parsing_failure", "symbolic_comparison_failure",
        ))
        precision_denominator = equation_pairs + equation_extra
        recall_denominator = equation_pairs + equation_missing
        document_taxonomy = (taxonomy_report or {}).get("documents", {}).get(document_name, {})
        segmentation = document_taxonomy.get("equation_segmentation_counts", {})

        return {
            "unit_level": coverage,
            "question_accuracy": question_accuracy,
            "reading_order_accuracy": reading_order.get("accuracy_proxy"),
            "reading_order_details": reading_order,
            "missing_extra_unit_counts": {
                kind: {"missing": counts["missing"], "extra": counts["extra"]}
                for kind, counts in sorted(by_type.items())
            },
            "structural_findings": {
                "question_number_mismatch_count": structure_errors.get("question_number_mismatch", 0),
                "extra_block_count": structure_errors.get("extra_block_in_ocr", 0),
                "missing_block_count": structure_errors.get("block_missing_in_ocr", 0),
                "missing_table_count": structure_errors.get("table_missing_in_ocr", 0) + structure_errors.get("table_not_rendered", 0),
                "unexpected_figure_count": structure_errors.get("unexpected_figure", 0),
                "missing_figure_count": structure_errors.get("figure_missing_in_ocr", 0) + structure_errors.get("figure_missing_or_misrendered", 0),
                "missing_equation_count": equation_missing,
                "extra_equation_count": equation_extra,
                "equation_merge_split_count": sum(segmentation.values()),
                "equation_segmentation_candidate_counts": segmentation,
            },
            "structural_error_rate": {
                "structural_errors": error_total,
                "reference_structural_units": reference_total,
                "rate": round(error_total / reference_total, 6) if reference_total else None,
                "definition": "Structural report findings plus missing/extra inline or display equations, divided by aligned reference structural units (table cells excluded).",
            },
            "equation_presence": {
                "matched_reference_ocr_equation_pairs": equation_pairs,
                "ocr_equations": equation_pairs + equation_extra,
                "reference_equations": equation_pairs + equation_missing,
                "precision": round(equation_pairs / precision_denominator, 6) if precision_denominator else None,
                "recall": round(equation_pairs / recall_denominator, 6) if recall_denominator else None,
            },
        }


def build_structure_evaluation_input(ocr_document_path, reference_document_path,
                                    alignment_path, structure_report_path,
                                    output_path, *, document_name="exam"):
    """Combine alignment rows and structural findings for the structure evaluator."""
    payload = {
        "rows": json.loads(Path(alignment_path).read_text(encoding="utf-8")),
        "ocr_document": json.loads(Path(ocr_document_path).read_text(encoding="utf-8")),
        "reference_document": json.loads(Path(reference_document_path).read_text(encoding="utf-8")),
        "structure_report": json.loads(Path(structure_report_path).read_text(encoding="utf-8")),
        "document_name": document_name,
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def main(input_path: Path, output_path: Path) -> Path:
    """Evaluate structural alignment from a JSON bundle and write the report.

    The input object requires ``rows`` and may include extracted unit maps or
    source documents, plus optional structure, math, and taxonomy reports.
    """
    source, destination = Path(input_path), Path(output_path)
    data = json.loads(source.read_text(encoding="utf-8"))
    rows = data["rows"]
    ocr_units = data.get("ocr_units") or (
        unit_lookup(data["ocr_document"]) if data.get("ocr_document") is not None else {}
    )
    reference_units = data.get("reference_units") or (
        unit_lookup(data["reference_document"])
        if data.get("reference_document") is not None else {}
    )
    alignment = AlignmentMetrics()
    reading_order = data.get("reading_order")
    if reading_order is None and data.get("reference_document") is not None:
        reading_order = alignment.reading_order(rows, data["reference_document"])
    reading_order = reading_order or {"accuracy_proxy": None}
    report = {
        "unit_level": alignment.coverage(rows),
        "reading_order": reading_order,
        "excluded_fraction": alignment.excluded_fraction(rows),
        "structural_metrics": StructuralMetrics(alignment).evaluate(
            rows,
            ocr_units,
            reference_units,
            reading_order,
            structure_report=data.get("structure_report"),
            math_report=data.get("math_report"),
            taxonomy_report=data.get("taxonomy_report"),
            document_name=data.get("document_name", "document"),
        ),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination
