
# error txonomy will be here
"""Classify unit-alignment edits and attach their report context."""

from __future__ import annotations

import re
from typing import Any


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


LATEX_SYNTAX_TOKEN = re.compile(r"^\\[A-Za-z]+$|^[{}_^$]$|^\\[\[\]]$")


class ErrorClassifier:
    """Apply report rules that separate notation errors from content errors.

    Broken LaTeX commands and delimiters are syntactic errors. Math-token
    changes that alter content, ordinary text edits, and figure/table-cell
    content changes are semantic. A whole-table placeholder mismatch follows
    the existing report convention and is classified as syntactic.
    """

    def classify(self, error: dict, unit_type: str) -> str:
        """Classify one token edit as ``syntactic`` or ``semantic``.

        The decision uses its token category, unit type, and whether either
        changed token looks like LaTeX syntax. It does not assess mathematical
        truth or answer correctness.
        """
        token_text = " ".join(str(error.get(key) or "") for key in ("gold", "ocr"))
        if unit_type in {"figure", "table", "table_cell"}:
            return "semantic" if unit_type in {"figure", "table_cell"} else "syntactic"
        if error.get("category") == "math_syntax" or any(
            LATEX_SYNTAX_TOKEN.match(token) for token in token_text.split()
        ):
            return "syntactic"
        return "semantic"


class LabeledAlignmentError:
    """Build a report-ready error carrying the IDs and method of its unit pair."""

    @staticmethod
    def from_row(error: dict, row: dict, error_class: str) -> dict[str, Any]:
        """Copy an edit and add its classification and alignment provenance.

        Original edit fields remain present so existing JSON consumers can
        continue reading token positions, categories, and OCR/gold values.
        """
        return {
            **error, "error_class": error_class,
            "ocr_unit_id": row.get("ocr_unit_id"), "gold_unit_id": row.get("gold_unit_id"),
            "match_method": row.get("match_method"),
            "used_parent_fallback": row.get("used_parent_fallback", False),
            "excluded": row.get("excluded", False),
        }
