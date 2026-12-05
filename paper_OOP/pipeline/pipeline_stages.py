"""Focused processing stages used by :class:`EvaluationPipeline`."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from paper_OOP.error_taxonomy_report import build_taxonomy_report
from paper_OOP.evaluation.evaluation_metrics import evaluate_pipeline
from paper_OOP.normalize_markdown import MarkdownNormalizer
from paper_OOP.segmentation import ExamMarkdownParser
from paper_OOP.structure_alignment import write_reports
from paper_OOP.unit_alignment import run_token_alignment
from paper_OOP.unit_extraction import document_units


@dataclass(frozen=True)
class TextPair:
    """OCR and reference text before or after normalization."""

    ocr: str
    reference: str


@dataclass(frozen=True)
class SegmentedPair:
    """Raw and normalized exam structures plus their saved file locations."""

    raw: TextPair
    normalized: TextPair
    raw_ocr: dict
    raw_reference: dict
    normalized_ocr: dict
    normalized_reference: dict
    paths: dict[str, Path]


@dataclass(frozen=True)
class AlignedPair:
    """Raw/normalized unit rows and structure/taxonomy findings."""

    raw_report: dict
    normalized_report: dict
    structure_report: dict
    taxonomy_report: dict

    @property
    def raw_rows(self):
        """Return raw unit alignment rows."""
        return self.raw_report["unit_alignments"]

    @property
    def normalized_rows(self):
        """Return normalized unit alignment rows."""
        return self.normalized_report["unit_alignments"]


class NormalizationStage:
    """Normalize the OCR and gold Markdown prepared by the input loader."""

    def __init__(self, markdown_normalizer=None):
        self.normalizer = markdown_normalizer or MarkdownNormalizer()

    def normalize_pair(self, loaded):
        """Return untouched source strings and their normalized Markdown pair."""
        return TextPair(loaded.ocr_markdown, loaded.gold_markdown), TextPair(
            self.normalizer.normalize(loaded.ocr_markdown),
            self.normalizer.normalize(loaded.gold_markdown),
        )


class SegmentationStage:
    """Segment raw and normalized Markdown and persist the four structures."""

    def __init__(self, parser=None):
        self.parser = parser or ExamMarkdownParser()

    def segment_pair(self, raw_text, normalized_text, paths, report_writer):
        """Parse both document variants and save each segmentation JSON file."""
        documents, locations = {}, {}
        for variant, text_pair in (("raw", raw_text), ("normalized", normalized_text)):
            for side, markdown in (("ocr", text_pair.ocr), ("reference", text_pair.reference)):
                exam = self.parser.parse(markdown)
                document = asdict(exam)
                path = paths.segmentations / side / f"{variant}.json"
                report_writer.write_json(path, document)
                documents[(variant, side)] = document
                locations[f"{variant}_{side}"] = path
        return SegmentedPair(
            raw_text,
            normalized_text,
            documents[("raw", "ocr")],
            documents[("raw", "reference")],
            documents[("normalized", "ocr")],
            documents[("normalized", "reference")],
            locations,
        )


class StructureAnalysisStage:
    """Write question-similarity and layout-error reports for normalized inputs."""

    def evaluate(self, segmented, paths, min_similarity):
        """Return structure findings after matching normalized question pairs."""
        _, report = write_reports(
            segmented.paths["normalized_ocr"],
            segmented.paths["normalized_reference"],
            paths.reports / "alignment_results.json",
            paths.reports / "structure_results.json",
            min_similarity=min_similarity,
        )
        return report


class AlignmentStage:
    """Align raw and normalized document units and attach raw text evidence."""

    def align_pair(self, segmented, structure_report, confidence_data, document_name,
                   min_similarity, report_writer, paths):
        """Run alignment twice, then build taxonomy and raw-text annotations."""
        raw_report = run_token_alignment(
            segmented.raw_ocr, segmented.raw_reference, min_similarity=min_similarity
        )
        normalized_report = run_token_alignment(
            segmented.normalized_ocr, segmented.normalized_reference,
            min_similarity=min_similarity,
        )
        raw_ocr_units = _unit_lookup(segmented.raw_ocr)
        raw_reference_units = _unit_lookup(segmented.raw_reference)
        normalized_rows = normalized_report["unit_alignments"]
        for row in normalized_rows:
            row["raw_ocr_text"] = (raw_ocr_units.get(row.get("ocr_unit_id")) or {}).get("text")
            row["raw_gold_text"] = (raw_reference_units.get(row.get("gold_unit_id")) or {}).get("text")

        taxonomy = build_taxonomy_report(
            raw_report["unit_alignments"],
            structure_report,
            segmented.raw_ocr,
            segmented.raw_reference,
            document_name,
            confidence_data=confidence_data,
        )
        report_writer.write_json(paths.reports / "error_taxonomy_results.json", taxonomy)
        return AlignedPair(raw_report, normalized_report, structure_report, taxonomy)


class MetricsStage:
    """Calculate CER, math, normalization, alignment, and structural metrics."""

    def evaluate(self, aligned, segmented, *, low_error_threshold, audit_rows,
                 document_name, min_similarity):
        """Build the combined report from precomputed alignments and stage results."""
        metrics = evaluate_pipeline(
            aligned.raw_rows,
            aligned.normalized_rows,
            segmented.raw_ocr,
            segmented.raw_reference,
            segmented.normalized_ocr,
            segmented.normalized_reference,
            segmented.raw.ocr,
            segmented.raw.reference,
            segmented.normalized.ocr,
            segmented.normalized.reference,
            low_error_threshold=low_error_threshold,
            audit_rows=audit_rows,
            document_name=document_name,
            min_similarity=min_similarity,
            structure_report=aligned.structure_report,
            taxonomy_report=aligned.taxonomy_report,
        )
        errors = aligned.structure_report["error_counts"]
        metrics["structure_error_counts"] = errors
        metrics["structure_error_counts_by_document"] = {document_name: errors}
        metrics["error_taxonomy_report"] = "reports/error_taxonomy_results.json"
        metrics["top_correction_experiment_candidates"] = aligned.taxonomy_report["aggregate"]["top_correction_experiment_candidates"]
        confidence = aligned.taxonomy_report["documents"][document_name]["confidence_analysis"]
        metrics["error_distribution_raw"]["by_document"][document_name]["confidence"] = confidence
        return metrics


def _unit_lookup(document):
    """Index extracted units by ID for pairing raw and normalized text."""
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
