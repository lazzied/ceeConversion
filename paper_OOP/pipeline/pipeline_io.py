"""Input loading and report-file writing for the evaluation pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelinePaths:
    """All pipeline output folders derived from one output directory."""

    output: Path
    documents: Path
    segmentations: Path
    reports: Path
    review: Path

    @classmethod
    def under(cls, output_dir):
        """Build standard output paths without creating them."""
        output = Path(output_dir)
        return cls(
            output,
            output / "documents",
            output / "segmentations",
            output / "reports",
            output / "review",
        )


@dataclass(frozen=True)
class LoadedInputs:
    """Source paths, original text, gold format, and optional OCR confidence."""

    ocr_path: Path
    gold_path: Path
    output_dir: Path
    ocr_markdown: str
    gold_markdown: str
    gold_format: str
    confidence_data: object | None = None


class PipelineInputLoader:
    """Read source documents and convert gold TeX to the shared Markdown form."""

    def __init__(self, tex_converter=None):
        from paper_OOP.latex_to_markdown import GoldTeXConverter

        self.tex_converter = tex_converter or GoldTeXConverter()

    def load(self, config) -> LoadedInputs:
        """Load OCR and gold inputs, validate non-empty text, and read confidence JSON."""
        ocr_path, gold_path = Path(config.ocr_path), Path(config.gold_path)
        ocr_markdown = ocr_path.read_text(encoding="utf-8")
        source = gold_path.read_text(encoding="utf-8")
        if gold_path.suffix.lower() == ".tex":
            gold_markdown = self.tex_converter.convert(source, normalize=False)
            gold_format = "tex"
        else:
            gold_markdown, gold_format = source, "markdown"
        if not ocr_markdown.strip() or not gold_markdown.strip():
            raise ValueError("OCR and gold documents must both contain text")
        confidence = None
        if config.ocr_structured_json is not None:
            confidence = json.loads(Path(config.ocr_structured_json).read_text(encoding="utf-8"))
        return LoadedInputs(
            ocr_path, gold_path, Path(config.output_dir),
            ocr_markdown, gold_markdown, gold_format, confidence,
        )


class ReportWriter:
    """Own output directories and UTF-8 Markdown, JSON, and JSONL files."""

    def paths(self, output_dir) -> PipelinePaths:
        """Create the standard output folders and return their paths."""
        paths = PipelinePaths.under(output_dir)
        for directory in (paths.output, paths.documents, paths.segmentations, paths.reports, paths.review):
            directory.mkdir(parents=True, exist_ok=True)
        return paths

    @staticmethod
    def write_text(path, content):
        """Write UTF-8 text after creating the parent directory."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    @classmethod
    def write_json(cls, path, value):
        """Write readable UTF-8 JSON with a trailing newline."""
        cls.write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")

    @classmethod
    def write_jsonl(cls, path, rows):
        """Write one JSON object per line, including an empty file for no rows."""
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        cls.write_text(path, content)

    def write_documents(self, paths, raw_pair, normalized_pair):
        """Save raw and normalized OCR/reference Markdown documents."""
        for side, raw, normalized in (
            ("ocr", raw_pair.ocr, normalized_pair.ocr),
            ("reference", raw_pair.reference, normalized_pair.reference),
        ):
            self.write_text(paths.documents / side / "raw.md", raw)
            self.write_text(paths.documents / side / "normalized.md", normalized)

    def write_run_reports(self, paths, metrics, summary, token_report, normalized_rows, audit_rows):
        """Write final metrics, alignment sidecars, audit sample, and run summary."""
        reports, review = paths.reports, paths.review
        self.write_json(reports / "token_alignment_results.json", {
            key: value for key, value in token_report.items() if key != "unit_alignments"
        })
        self.write_jsonl(review / "alignment_pairs.jsonl", normalized_rows)
        self.write_jsonl(review / "audit_sample.jsonl", audit_rows)
        self.write_json(reports / "metrics_results.json", metrics)
        self.write_json(reports / "run_summary.json", summary)
