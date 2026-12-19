"""Summaries of the kinds of errors found during alignment."""

from collections import Counter, defaultdict

from paper.evaluation.metrics.cer_evaluation import CerEvaluator

GREEK_COMMANDS = {
    "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta",
    "theta", "vartheta", "iota", "kappa", "lambda", "mu", "nu", "xi", "pi",
    "varpi", "rho", "varrho", "sigma", "varsigma", "tau", "upsilon", "phi",
    "varphi", "chi", "psi", "omega", "Gamma", "Delta", "Theta", "Lambda",
    "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega",
}
GREEK_CHARS = set("αβγδεζηθικλμνξοπρστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ")
MATH_OPERATORS = set("+-−–×·*/÷=<>≤≥≠≈∼∝±∓")
DELIMITERS = set("{}[]()|\\$")


class ErrorBreakdown:
    """Group token edits and character confusions by useful error categories."""

    def evaluate(self, rows, ocr_units=None, reference_units=None):
        """Count errors by class, unit, operation, and math subtype.

        When unit lookups are supplied, the result also includes the top 50
        gold-to-OCR character substitutions.
        """
        by_class, by_unit, by_operation = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
        confusions, math_confusions, math_subtypes = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
        for row in rows:
            if row.get("operation") != "match" or not row.get("count_in_metrics", True):
                continue
            for error in row.get("token_errors", []):
                category = error.get("category") or "other_text"
                operation = error.get("operation", "unknown")
                by_class[category][operation] += 1
                by_unit[row.get("unit_type", "unknown")][operation] += 1
                by_operation[operation][category] += 1
                subtype = None
                if category in {"math", "math_syntax"}:
                    subtype = self.math_subtype(error.get("gold") or error.get("ocr"))
                    math_subtypes[subtype][operation] += 1
                if operation == "substitution":
                    pair = (error.get("gold") or "", error.get("ocr") or "")
                    confusions[category][pair] += 1
                    if subtype is not None:
                        math_confusions[subtype][pair] += 1
        report = {
            "by_content_class": {key: dict(value) for key, value in sorted(by_class.items())},
            "by_unit_type": {key: dict(value) for key, value in sorted(by_unit.items())},
            "by_operation": {key: dict(value) for key, value in sorted(by_operation.items())},
            "by_math_subtype": {key: dict(value) for key, value in sorted(math_subtypes.items())},
            "substitution_confusions_by_class": {
                key: [
                    {"gold": gold, "ocr": ocr, "count": count}
                    for (gold, ocr), count in value.most_common(50)
                ]
                for key, value in sorted(confusions.items())
            },
            "math_substitution_confusions": {
                key: [
                    {"gold": gold, "ocr": ocr, "count": count}
                    for (gold, ocr), count in value.most_common(50)
                ]
                for key, value in sorted(math_confusions.items())
            },
            "confidence": {
                "available": False,
                "reason": "PaddleOCR-VL result confidence is not currently mapped to aligned text units.",
            },
        }
        if ocr_units is not None and reference_units is not None:
            report["top_50_character_confusions"] = CerEvaluator().confusion_table(
                rows, ocr_units, reference_units
            )
        return report

    @staticmethod
    def math_subtype(token):
        """Classify a math token using the shared Greek/operator constants."""
        value = str(token or "")
        bare = value[1:] if value.startswith("\\") else value
        if (value.startswith("\\") and bare in GREEK_COMMANDS) or any(
            char in GREEK_CHARS for char in value
        ):
            return "greek_letters"
        if value.isdigit():
            return "digits"
        if value in {"^", "_"}:
            return "superscript_subscript"
        if value.startswith("\\"):
            return "latex_commands"
        if value.isalpha():
            return "latin_letters"
        if value in MATH_OPERATORS:
            return "operators"
        if value in DELIMITERS:
            return "braces_and_delimiters"
        return "other_math"
