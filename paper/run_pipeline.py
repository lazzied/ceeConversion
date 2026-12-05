"""Legacy entry point for the object-oriented OCR evaluation pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Preserve ``python paper/run_pipeline.py`` as well as ``python -m paper.run_pipeline``.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from paper_OOP.pipeline import (
    DEFAULT_GOLD,
    DEFAULT_OCR,
    DEFAULT_OUTPUT,
    EvaluationPipeline,
    PipelineConfig,
)


def run_pipeline(ocr_path=DEFAULT_OCR, gold_path=DEFAULT_GOLD, output_dir=DEFAULT_OUTPUT, *,
                 min_similarity=0.35, low_error_threshold=0.05, audit_size=30,
                 skip_compile=False, ocr_structured_json=None):
    """Keep the established function interface while delegating to the pipeline."""
    config = PipelineConfig(
        Path(ocr_path),
        Path(gold_path),
        Path(output_dir),
        min_similarity=min_similarity,
        low_error_threshold=low_error_threshold,
        audit_size=audit_size,
        skip_compile=skip_compile,
        ocr_structured_json=(Path(ocr_structured_json) if ocr_structured_json else None),
    )
    return EvaluationPipeline().run(config)


def main(ocr_path=DEFAULT_OCR, gold_path=DEFAULT_GOLD, output_dir=DEFAULT_OUTPUT, *,
         min_similarity=0.35, low_error_threshold=0.05, audit_size=30,
         skip_compile=False, ocr_structured_json=None):
    """Run the evaluation and print its compact JSON summary."""
    summary = run_pipeline(
        ocr_path,
        gold_path,
        output_dir,
        min_similarity=min_similarity,
        low_error_threshold=low_error_threshold,
        audit_size=audit_size,
        skip_compile=skip_compile,
        ocr_structured_json=ocr_structured_json,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def _parse_args(argv=None):
    """Parse command-line options without mixing CLI details into pipeline code."""
    parser = argparse.ArgumentParser(description="Evaluate extracted exam Markdown against a reference.")
    parser.add_argument("--ocr", type=Path, default=DEFAULT_OCR)
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--ocr-structured-json", type=Path)
    parser.add_argument("--min-similarity", type=float, default=0.35)
    parser.add_argument("--low-error-threshold", type=float, default=0.05)
    parser.add_argument("--audit-size", type=int, default=30)
    parser.add_argument("--skip-compile", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    main(
        args.ocr,
        args.gold,
        args.output,
        ocr_structured_json=args.ocr_structured_json,
        min_similarity=args.min_similarity,
        low_error_threshold=args.low_error_threshold,
        audit_size=args.audit_size,
        skip_compile=args.skip_compile,
    )
