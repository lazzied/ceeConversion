"""Compatibility imports for structure reports implemented in ``paper_OOP``."""

from paper_OOP.evaluation.comparison import structure_comparison as _implementation

PROJECT_ROOT = _implementation.PROJECT_ROOT
SIMILARITY_BACKEND = _implementation.SIMILARITY_BACKEND
load_segmentation = _implementation.load_segmentation
flatten_questions = _implementation.flatten_questions
question_alignment_score = _implementation.question_alignment_score
align_questions = _implementation.align_questions
detect_structure_errors = _implementation.detect_structure_errors
run_alignment = _implementation.run_alignment
write_reports = _implementation.write_reports
main = _implementation.main


def __getattr__(name):
    """Keep legacy imports of helper functions working during migration."""
    try:
        return getattr(_implementation, name)
    except AttributeError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
