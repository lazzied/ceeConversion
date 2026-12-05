"""Configuration and orchestration for the document-evaluation stages."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from paper_OOP.pipeline.pipeline_audit import AuditSampler
from paper_OOP.pipeline.pipeline_compile import CompileStage
from paper_OOP.pipeline.pipeline_io import PipelineInputLoader, ReportWriter
from paper_OOP.pipeline.pipeline_stages import (
    AlignmentStage,
    MetricsStage,
    NormalizationStage,
    SegmentationStage,
    StructureAnalysisStage,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OCR = PROJECT_ROOT / "data/input/exam.md"
DEFAULT_GOLD = PROJECT_ROOT / "Gaokao-Math-Problems-Compilation/content/2024/national_paper_a_liberal.tex"
DEFAULT_OUTPUT = PROJECT_ROOT / "paper/results"


@dataclass(frozen=True)
class PipelineConfig:
    """All paths and thresholds that control one pipeline run."""

    ocr_path: Path = DEFAULT_OCR
    gold_path: Path = DEFAULT_GOLD
    output_dir: Path = DEFAULT_OUTPUT
    min_similarity: float = 0.35
    low_error_threshold: float = 0.05
    audit_size: int = 30
    skip_compile: bool = False
    ocr_structured_json: Path | None = None

    def validate(self):
        """Reject invalid thresholds and sizes before any files are written."""
        if not 0.0 <= self.min_similarity <= 1.0:
            raise ValueError("min_similarity must be between 0 and 1")
        if not 0.0 <= self.low_error_threshold <= 1.0:
            raise ValueError("low_error_threshold must be between 0 and 1")
        if self.audit_size < 0:
            raise ValueError("audit_size must be nonnegative")


class EvaluationPipeline:
    """Coordinate input, normalization, segmentation, alignment, and reports."""

    def __init__(self, *, input_loader=None, normalizer=None, segmenter=None,
                 structure_analyzer=None, aligner=None, metrics=None, auditor=None,
                 compiler=None, report_writer=None):
        self.input_loader = input_loader or PipelineInputLoader()
        self.normalizer = normalizer or NormalizationStage()
        self.segmenter = segmenter or SegmentationStage()
        self.structure_analyzer = structure_analyzer or StructureAnalysisStage()
        self.aligner = aligner or AlignmentStage()
        self.metrics = metrics or MetricsStage()
        self.auditor = auditor or AuditSampler()
        self.compiler = compiler or CompileStage()
        self.report_writer = report_writer or ReportWriter()

    def run(self, config: PipelineConfig):
        """Run the configured stages and return the compact run summary."""
        config.validate()
        loaded = self.input_loader.load(config)
        raw_text, normalized_text = self.normalizer.normalize_pair(loaded)
        paths = self.report_writer.paths(config.output_dir)
        self.report_writer.write_documents(paths, raw_text, normalized_text)
        segmented = self.segmenter.segment_pair(raw_text, normalized_text, paths, self.report_writer)

        structure_report = self.structure_analyzer.evaluate(
            segmented, paths, config.min_similarity
        )
        aligned = self.aligner.align_pair(
            segmented,
            structure_report,
            loaded.confidence_data,
            loaded.ocr_path.name,
            config.min_similarity,
            self.report_writer,
            paths,
        )
        audit_path = paths.review / "audit_sample.jsonl"
        audit_rows = self.auditor.sample(
            aligned.normalized_rows,
            segmented.raw_ocr,
            segmented.raw_reference,
            size=config.audit_size,
            previous_path=audit_path,
        )
        metrics = self.metrics.evaluate(
            aligned,
            segmented,
            low_error_threshold=config.low_error_threshold,
            audit_rows=audit_rows,
            document_name=loaded.ocr_path.name,
            min_similarity=config.min_similarity,
        )
        metrics["markdown_to_latex_compile"] = self._compile(config, raw_text, normalized_text)
        metrics["inputs"] = self._input_summary(loaded, config)
        metrics["audit_sample"] = {
            "requested": config.audit_size,
            "written": len(audit_rows),
            "file": "review/audit_sample.jsonl",
        }
        summary = self._summary(segmented, aligned, metrics)
        self.report_writer.write_run_reports(
            paths, metrics, summary, aligned.normalized_report,
            aligned.normalized_rows, audit_rows,
        )
        return summary

    def _compile(self, config, raw_text, normalized_text):
        """Compile raw OCR, normalized OCR, and normalized gold unless skipped."""
        if config.skip_compile:
            return {"skipped": True, "reason": "--skip-compile"}
        results = [
            self.compiler.run(raw_text.ocr, "raw_ocr", config.output_dir),
            self.compiler.run(normalized_text.ocr, "normalized_ocr", config.output_dir),
            self.compiler.run(normalized_text.reference, "normalized_gold", config.output_dir),
        ]
        baseline = [result for result in results if result["label"] == "raw_ocr"]
        return {
            "raw_baseline_successes": sum(result["compile_success"] for result in baseline),
            "raw_baseline_attempts": len(baseline),
            "raw_baseline_compile_rate": round(
                sum(result["compile_success"] for result in baseline) / len(baseline), 4
            ) if baseline else None,
            "checks": results,
        }

    @staticmethod
    def _input_summary(loaded, config):
        """Serialize source paths and the detected gold input format."""
        return {
            "ocr": str(loaded.ocr_path.resolve()),
            "gold": str(loaded.gold_path.resolve()),
            "gold_format": loaded.gold_format,
            "output_dir": str(Path(config.output_dir).resolve()),
        }

    @staticmethod
    def _summary(segmented, aligned, metrics):
        """Build the compact run summary from stage results."""
        questions = lambda document: sum(
            len(section.get("questions", [])) for section in document.get("sections", [])
        )
        token_report = aligned.normalized_report
        return {
            "ocr_questions": questions(segmented.normalized_ocr),
            "gold_questions": questions(segmented.normalized_reference),
            "similarity_backend": token_report["similarity_backend"],
            "outputs": [
                "reports/alignment_results.json",
                "reports/structure_results.json",
                "reports/error_taxonomy_results.json",
                "reports/token_alignment_results.json",
                "reports/metrics_results.json",
                "review/alignment_pairs.jsonl",
                "review/audit_sample.jsonl",
                "reports/run_summary.json",
            ],
            "alignment_methods": token_report["match_method_counts"],
            "comparison_methods": token_report["comparison_method_counts"],
            "parent_fallback_pair_count": sum(
                bool(row.get("used_parent_fallback")) for row in aligned.normalized_rows
            ),
            "excluded_units": token_report["excluded"],
            "syntax_semantic_errors": token_report["error_counts"],
            "math_evaluation": {
                variant: {
                    "status": metrics[f"{variant}_multi_level_math_evaluation"]["status"],
                    "counts": metrics[f"{variant}_multi_level_math_evaluation"]["counts"],
                    "penalty_count": metrics[f"{variant}_multi_level_math_evaluation"]["penalty_count"],
                }
                for variant in ("raw", "normalized")
            },
            "structural_metrics": {
                "normalized": metrics["structural_metrics"]["normalized"]["unit_level"],
                "question_accuracy": metrics["structural_metrics"]["normalized"]["question_accuracy"],
                "reading_order_accuracy": metrics["structural_metrics"]["normalized"]["reading_order_accuracy"],
            },
        }


def run_pipeline(ocr_path=DEFAULT_OCR, gold_path=DEFAULT_GOLD, output_dir=DEFAULT_OUTPUT, *,
                 min_similarity=0.35, low_error_threshold=0.05, audit_size=30,
                 skip_compile=False, ocr_structured_json=None):
    """Compatibility API for callers using the previous function interface."""
    config = PipelineConfig(
        Path(ocr_path), Path(gold_path), Path(output_dir), min_similarity,
        low_error_threshold, audit_size, skip_compile,
        Path(ocr_structured_json) if ocr_structured_json is not None else None,
    )
    return EvaluationPipeline().run(config)


def main(ocr_path=DEFAULT_OCR, gold_path=DEFAULT_GOLD, output_dir=DEFAULT_OUTPUT, **options):
    """Run the default pipeline entry point and print its summary report."""
    summary = run_pipeline(ocr_path, gold_path, output_dir, **options)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary
