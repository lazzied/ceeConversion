"""Public API for configuring and running the OCR evaluation pipeline."""

from .pipeline import (
    DEFAULT_GOLD,
    DEFAULT_OCR,
    DEFAULT_OUTPUT,
    EvaluationPipeline,
    PipelineConfig,
    main,
    run_pipeline,
)

__all__ = [
    "DEFAULT_GOLD",
    "DEFAULT_OCR",
    "DEFAULT_OUTPUT",
    "EvaluationPipeline",
    "PipelineConfig",
    "main",
    "run_pipeline",
]
