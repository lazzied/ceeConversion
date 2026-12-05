"""Top-level orchestration for OCR evaluation metric services."""

from dataclasses import dataclass

from paper_OOP.unit_extraction import document_units
from .cer_evaluation import CerEvaluator
from .error_breakdown import ErrorBreakdown
from .math_evaluation import MathEvaluator
from .normalization_impact import NormalizationImpact
from .structure_evaluation import AlignmentMetrics
from .structure_evaluation import StructuralMetrics


@dataclass
class DocumentVariant:
    """Inputs for one scoring pass, either raw or normalized."""

    rows: list
    ocr_document: dict
    reference_document: dict
    ocr_markdown: str
    reference_markdown: str


class PipelineEvaluator:
    """Assemble text, math, alignment, normalization, and structure reports."""

    def __init__(self, raw: DocumentVariant, normalized: DocumentVariant, *,
                 low_error_threshold=0.05, audit_rows=None, document_name="document",
                 min_similarity=0.35, structure_report=None, taxonomy_report=None):
        self.raw = raw
        self.normalized = normalized
        self.options = {
            "low_error_threshold": low_error_threshold,
            "audit_rows": audit_rows,
            "document_name": document_name,
            "min_similarity": min_similarity,
            "structure_report": structure_report,
            "taxonomy_report": taxonomy_report,
        }

    def evaluate(self):
        """Run each focused evaluator and assemble the stable report dictionary."""
        raw_ocr_units = _unit_lookup(self.raw.ocr_document)
        raw_reference_units = _unit_lookup(self.raw.reference_document)
        normalized_ocr_units = _unit_lookup(self.normalized.ocr_document)
        normalized_reference_units = _unit_lookup(self.normalized.reference_document)

        cer = CerEvaluator()
        raw_cer = cer.evaluate(self.raw.rows, raw_ocr_units, raw_reference_units)
        normalized_cer = cer.evaluate(
            self.normalized.rows, normalized_ocr_units, normalized_reference_units
        )
        raw_exact = cer.exact_match_rate(self.raw.rows)["exact_match"]
        normalized_exact = cer.exact_match_rate(self.normalized.rows)["exact_match"]

        math = MathEvaluator()
        raw_math = math.evaluate(self.raw.rows, variant="raw")
        normalized_math = math.evaluate(self.normalized.rows, variant="normalized")
        alignment = AlignmentMetrics()
        raw_reading_order = alignment.reading_order(
            self.raw.rows,
            self.raw.reference_document,
        )
        normalized_reading_order = alignment.reading_order(
            self.normalized.rows,
            self.normalized.reference_document,
        )
        structural = StructuralMetrics()
        raw_structural = {
            "unit_level": alignment.coverage(self.raw.rows),
            "question_accuracy": alignment.question_accuracy(
                self.raw.rows, raw_ocr_units, raw_reference_units
            ),
            "reading_order_accuracy": raw_reading_order.get("accuracy_proxy"),
        }
        normalized_structural = structural.evaluate(
            self.normalized.rows,
            normalized_ocr_units,
            normalized_reference_units,
            normalized_reading_order,
            structure_report=self.options.get("structure_report"),
            math_report=normalized_math,
            taxonomy_report=self.options.get("taxonomy_report"),
            document_name=self.options.get("document_name", "document"),
        )

        impact = NormalizationImpact().evaluate(self.raw, self.normalized)
        distribution = ErrorBreakdown().evaluate(self.raw.rows)
        manual_review = alignment.human_review(self.options.get("audit_rows") or [])
        raw_error_rate = raw_cer["overall"]["cer"]
        document_name = self.options["document_name"]

        return {
            "alignment_backend": _alignment_backend(self.raw.rows),
            "raw_do_nothing_baseline": raw_cer,
            "normalized_ocr_vs_normalized_gold": normalized_cer,
            "raw_mixed_script_cer": raw_cer,
            "normalized_mixed_script_cer": normalized_cer,
            "raw_multi_level_math_evaluation": raw_math,
            "normalized_multi_level_math_evaluation": normalized_math,
            "exact_match_before_normalization": raw_exact,
            "exact_match_after_normalization": normalized_exact,
            "reading_order_after_normalization": normalized_reading_order,
            "structural_metrics": {
                "raw": raw_structural,
                "normalized": normalized_structural,
            },
            "alignment_quality": {
                "raw_coverage": alignment.coverage(self.raw.rows),
                "normalized_coverage": alignment.coverage(self.normalized.rows),
                "manual_review": manual_review,
            },
            "unit_outcomes_after_normalization": impact["outcomes"],
            "normalization_correct_character_harm": impact["character_harm"],
            "top_50_gold_to_ocr_character_confusions_raw": CerEvaluator().confusion_table(
                self.raw.rows, raw_ocr_units, raw_reference_units
            ),
            "error_distribution_raw": {
                "document": document_name,
                "by_document": {document_name: distribution},
            },
            "excluded_unit_fraction": {
                "raw": alignment.excluded_fraction(self.raw.rows),
                "normalized": alignment.excluded_fraction(self.normalized.rows),
            },
            "gate": {
                "raw_cer_threshold": self.options["low_error_threshold"],
                "raw_cer_is_low": raw_error_rate is not None and raw_error_rate <= self.options["low_error_threshold"],
                "recommendation": "prioritize_detection_and_guards" if raw_error_rate is not None and raw_error_rate <= self.options["low_error_threshold"] else "correction_may_be_valuable",
            },
            "notes": {
                "cer_classes": "Mixed-script CER compares only CJK and Latin characters outside inline/display dollar math within aligned units; figures, tables, equation text, and structural labels are excluded.",
                "math_evaluation": "MME runs after the existing unit alignment for raw and normalized variants; inline equations pair by position within each unit, and display equations use their aligned equation rows.",
                "raw_baseline": "OCR input is measured before shared style normalization; gold TeX has only been structurally converted to Markdown.",
                "unit_outcomes": "better/worse/same compare mixed-script CER edit distance before and after normalization; perfect means zero normalized edit distance.",
            },
        }


def evaluate_pipeline(raw_rows, normalized_rows, raw_ocr_document, raw_reference_document,
                      normalized_ocr_document, normalized_reference_document,
                      raw_ocr_markdown, raw_reference_markdown,
                      normalized_ocr_markdown, normalized_reference_markdown,
                      *, low_error_threshold=0.05, audit_rows=None,
                      document_name="document", min_similarity=0.35,
                      structure_report=None, taxonomy_report=None):
    """Compatibility function matching the existing pipeline call signature."""
    raw = DocumentVariant(
        raw_rows, raw_ocr_document, raw_reference_document,
        raw_ocr_markdown, raw_reference_markdown,
    )
    normalized = DocumentVariant(
        normalized_rows, normalized_ocr_document, normalized_reference_document,
        normalized_ocr_markdown, normalized_reference_markdown,
    )
    return PipelineEvaluator(
        raw,
        normalized,
        low_error_threshold=low_error_threshold,
        audit_rows=audit_rows,
        document_name=document_name,
        min_similarity=min_similarity,
        structure_report=structure_report,
        taxonomy_report=taxonomy_report,
    ).evaluate()


def _unit_lookup(document):
    """Index all extracted units by ID for use by the metric services."""
    _, groups = document_units(document)
    return {
        unit["unit_id"]: unit
        for group in groups.values()
        for unit in [
            group["question"],
            *group["sub_questions"],
            *group["display_equations"],
            *group["content_units"],
        ]
    }


def _alignment_backend(rows):
    """Read the backend recorded on aligned rows, with a standard fallback."""
    return next(
        (row["similarity_backend"] for row in rows if row.get("similarity_backend")),
        "difflib.SequenceMatcher",
    )
