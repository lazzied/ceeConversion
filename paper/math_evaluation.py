"""Compatibility API for mathematical metrics implemented in ``paper_OOP``."""

import paper_OOP.evaluation.metrics.math_evaluation as _math
from paper_OOP.evaluation.metrics.cer_evaluation import CerEvaluator, _text_script_records
from paper_OOP.evaluation.metrics.math_evaluation import (
    MathEvaluator,
    MathExpressionComparator,
    MathExpressionExtractor,
    MathExpressionParser,
)

math_expressions = _math.math_expressions
mixed_script_cer = CerEvaluator().mixed_script_cer
mixed_cer = _math.mixed_cer
multi_level_math_evaluation = _math.multi_level_math_evaluation


def __getattr__(name):
    """Preserve access to helper functions used by older evaluation code."""
    try:
        return getattr(_math, name)
    except AttributeError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
