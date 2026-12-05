"""Compatibility exports for alignment helpers implemented in ``paper_OOP``."""

from paper_OOP.alignment_core import (
    SIMILARITY_BACKEND,
    align_questions,
    matching_stage,
    monotonic_alignment,
    similarity,
)

__all__ = [
    "SIMILARITY_BACKEND",
    "align_questions",
    "matching_stage",
    "monotonic_alignment",
    "similarity",
]
