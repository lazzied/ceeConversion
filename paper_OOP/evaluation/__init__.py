"""Reusable evaluation services, imported lazily to keep legacy adapters acyclic."""

_EXPORTS = {
    "AlignmentMetrics": ".structure_evaluation",
    "CerEvaluator": ".cer_evaluation",
    "ErrorBreakdown": ".error_breakdown",
    "MathEvaluator": ".math_evaluation",
    "MathExpressionComparator": ".math_evaluation",
    "MathExpressionExtractor": ".math_evaluation",
    "MathExpressionParser": ".math_evaluation",
    "NormalizationImpact": ".normalization_impact",
    "PipelineEvaluator": ".evaluation_metrics",
    "StructuralMetrics": ".structure_evaluation",
    "evaluate_pipeline": ".evaluation_metrics",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    """Load a service only when requested, avoiding eager circular imports."""
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module = import_module(module_name, __name__)
    return getattr(module, name)
