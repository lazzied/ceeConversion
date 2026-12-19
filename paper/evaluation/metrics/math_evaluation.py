"""LaTeX extraction, SymPy parsing, and multi-level mathematical evaluation."""

from __future__ import annotations
import json
import re
from collections import Counter
from pathlib import Path
from sympy import And, Basic, Contains, Eq, FiniteSet, Function, Interval, Not, S, Tuple, srepr, simplify
from sympy import GreaterThan, LessThan, StrictGreaterThan, StrictLessThan
from sympy.logic.boolalg import Xor
from sympy.parsing.latex import parse_latex
from paper.utility.tokenizer import MathSpanExtractor
from ...utility.edit_distance import edit_alignment


class MathExpressionExtractor:
    """Extract inline and display equations using shared span rules."""

    def __init__(self, span_extractor=None):
        self.span_extractor = span_extractor or MathSpanExtractor()

    def extract(self, text, *, inline_only=False):
        """Return equation text and delimiter in document order."""
        found = []
        for span in self.span_extractor.extract(text):
            if inline_only and span.delimiter != "$":
                continue
            found.append({"delimiter": span.delimiter, "expression": span.expression.strip()})
        return found


class MathExpressionParser:
    """Normalize and parse the supported exam-style LaTeX subset into SymPy."""

    def split_top_level(self, text, separator):
        """Split on separators outside nested braces, parentheses, and brackets."""
        parts, start, depth, index = [], 0, 0, 0
        while index < len(text):
            if text.startswith(r"\{", index):
                depth += 1
                index += 2
                continue
            if text.startswith(r"\}", index):
                depth = max(0, depth - 1)
                index += 2
                continue
            char = text[index]
            if char in "({[":
                depth += 1
            elif char in ")}]":
                depth = max(0, depth - 1)
            command_prefix = text.startswith(separator, index)
            if command_prefix and separator in {r"\in", r"\notin"}:
                after_command = index + len(separator)
                command_prefix = after_command == len(text) or not text[after_command].isalpha()
            if depth == 0 and command_prefix:
                parts.append(text[start:index].strip())
                index += len(separator)
                start = index
                continue
            index += 1
        parts.append(text[start:].strip())
        return parts


    def normalize(self, expression):
        """Normalize common harmless LaTeX variants before symbolic parsing."""
        value = str(expression or "").strip()
        value = re.sub(r"(?:\\\s*)?\([^()]*\\text\{[^{}]*\}[^()]*\)\s*$", "", value)
        value = re.sub(r"\\(?:left|right)\s*", "", value)
        value = re.sub(r"\\\s+", " ", value)
        value = re.sub(r"\\(?:,|;|:|!|quad|qquad)\s*", " ", value)
        value = re.sub(r"\\d?frac\b", r"\\frac", value)
        value = re.sub(
            r"\\frac\s*(?!\{)(\\[A-Za-z]+|[A-Za-z0-9])\s*(\\[A-Za-z]+|[A-Za-z0-9])",
            r"\\frac{\1}{\2}", value,
        )
        value = re.sub(r"\\bar\s*\{([^{}]+)\}", r"\\overline{\1}", value)
        value = re.sub(r"\\bar\s*([A-Za-z])", r"\\overline{\1}", value)
        value = re.sub(r"\\sqrt\s*([A-Za-z0-9])", r"\\sqrt{\1}", value)
        value = re.sub(r"\\(?:boldsymbol|mathbf|mathrm)\s*\{([^{}]+)\}", r"\1", value)
        value = re.sub(r"\\text\s*\{([^{}]*)\}", "", value)
        value = re.sub(r"\\(?:emptyset|varnothing)\b", r"\\{\\}", value)
        value = re.sub(r"(\d+(?:\.\d+)?)\s*\\%", r"\\frac{\1}{100}", value)
        # SymPy's Lark grammar accepts implicit products generally, but not after
        # every accent command. Make those products explicit.
        value = re.sub(r"(\\overline\{[^{}]+\})\s*(?=[A-Za-z0-9(])", r"\1*", value)
        return value.rstrip(" ;，。;")


    def parse_finite_set(self, value):
        """Parse a LaTeX finite-set literal, including nested expression items."""
        match = re.fullmatch(r"\\\{(.*)\\\}", value, re.S)
        if not match:
            return None
        contents = match.group(1).strip()
        if not contents:
            return S.EmptySet
        builder = self.split_top_level(contents, r"\mid")
        if len(builder) == 1:
            builder = self.split_top_level(contents, "|")
        if len(builder) == 2:
            return Function("SetBuilder")(
                self.parse(builder[0]), self.parse(builder[1])
            )
        return FiniteSet(*(self.parse(item) for item in self.split_top_level(contents, ",") if item))


    def parse(self, expression):
        """Parse exam-style LaTeX with SymPy's Lark parser and strict fallback."""
        value = self.normalize(expression)
        relation_parts = self.split_top_level(value, r"\notin")
        if len(relation_parts) == 2:
            lhs, rhs_text = relation_parts
            rhs = self.parse_finite_set(rhs_text)
            if rhs is None:
                rhs = {
                    r"\mathbb{R}": S.Reals, r"\mathbb{Z}": S.Integers,
                    r"\mathbb{Q}": S.Rationals, r"\mathbb{C}": S.Complexes,
                    r"\mathbb{N}": S.Naturals,
                }.get(rhs_text)
            if rhs is None:
                return Function("NotInSet")(
                    self.parse(lhs), Function("SetRef")(self.parse(rhs_text))
                )
            return Not(Contains(self.parse(lhs), rhs, evaluate=False), evaluate=False)
        relation_parts = self.split_top_level(value, r"\in")
        if len(relation_parts) == 2:
            lhs, rhs_text = relation_parts
            rhs_text = rhs_text.strip()
            sets = {
                r"\mathbb{R}": S.Reals, r"\mathbb{Z}": S.Integers,
                r"\mathbb{Q}": S.Rationals, r"\mathbb{C}": S.Complexes,
                r"\mathbb{N}": S.Naturals,
            }
            rhs = sets.get(rhs_text)
            if rhs is None:
                rhs = self.parse_finite_set(rhs_text)
            if rhs is None:
                # An uppercase identifier in membership position denotes an
                # unknown set. Keep it symbolic instead of treating it as an
                # algebraic variable and failing SymPy's Set type check.
                rhs_expr = self.parse(rhs_text)
                rhs = Function("SetRef")(rhs_expr)
                return Function("InSet")(self.parse(lhs), rhs)
            return Contains(self.parse(lhs), rhs, evaluate=False)

        for operator, relation in (
            (r"\ge", GreaterThan), (r"\le", LessThan),
            (">", StrictGreaterThan), ("<", StrictLessThan),
        ):
            chain = self.split_top_level(value, operator)
            if len(chain) > 2:
                expressions = [self.parse(part) for part in chain]
                return And(*(relation(left, right, evaluate=False)
                             for left, right in zip(expressions, expressions[1:])))

        set_expr = self.parse_finite_set(value)
        if set_expr is not None:
            return set_expr
        interval_match = re.fullmatch(r"([\[\]])(.*),(.*)([\[\]])", value, re.S)
        if interval_match and interval_match.group(1) == "[" and interval_match.group(4) == "]":
            return Interval(
                self.parse(interval_match.group(2).strip()),
                self.parse(interval_match.group(3).strip()),
            )
        if len(value) > 2 and value[0] in "[]" and value[-1] in "[]":
            interval_parts = self.split_top_level(value[1:-1], ",")
            if len(interval_parts) == 2:
                return Interval(
                    self.parse(interval_parts[0]), self.parse(interval_parts[1]),
                    left_open=value[0] == "]", right_open=value[-1] == "[",
                )
        cases_match = re.fullmatch(r"\\begin\{cases\}(.*?)\\end\{cases\}", value, re.S)
        if cases_match:
            rows = [part.strip().rstrip(",") for part in re.split(r"\\\\", cases_match.group(1)) if part.strip()]
            parsed_rows = []
            for row in rows:
                expression_part = row.split("&", 1)[0].strip().rstrip(",")
                if expression_part:
                    parsed_rows.append(self.parse(expression_part))
            if parsed_rows:
                return Tuple(*parsed_rows)
        tuple_match = re.fullmatch(r"\((.*)\)", value, re.S)
        if tuple_match:
            tuple_parts = self.split_top_level(tuple_match.group(1), ",")
            if len(tuple_parts) > 1:
                return Tuple(*(self.parse(part) for part in tuple_parts if part))
        comma_parts = self.split_top_level(value, ",")
        if len(comma_parts) > 1:
            return Tuple(*(self.parse(part) for part in comma_parts if part))
        for operator, function_name in ((r"\cap", "Intersection"), (r"\cup", "Union"), (r"\setminus", "SetDifference")):
            parts = self.split_top_level(value, operator)
            if len(parts) == 2:
                return Function(function_name)(
                    Function("SetRef")(self.parse(parts[0])),
                    Function("SetRef")(self.parse(parts[1])),
                )
        equality_parts = self.split_top_level(value, "=")
        if len(equality_parts) == 2:
            rhs_set = self.parse_finite_set(equality_parts[1])
            rhs = rhs_set if rhs_set is not None else self.parse(equality_parts[1])
            return Eq(self.parse(equality_parts[0]), rhs, evaluate=False)

        try:
            parsed = parse_latex(value, backend="lark")
            if isinstance(parsed, Basic):
                return parsed
            # Lark returns a raw ambiguity tree for inputs such as f(x); use
            # ANTLR's complete parse instead of letting that tree become a false failure.
            return parse_latex(value, backend="antlr", strict=True)
        except ImportError as lark_error:
            # ANTLR is retained for installations that do not have Lark available.
            try:
                return parse_latex(value, backend="antlr", strict=True)
            except Exception as antlr_error:
                raise ImportError(
                    "No usable SymPy LaTeX parser. Install the project requirements, "
                    "including lark, sympy, and antlr4-python3-runtime."
                ) from antlr_error
        except Exception as lark_error:
            # Lark handles the common exam subset better; strict ANTLR parsing can
            # still accept constructs not yet covered by Lark (for example cases).
            try:
                return parse_latex(value, backend="antlr", strict=True)
            except Exception:
                raise lark_error


class MathExpressionComparator:
    """Compare parsed expressions by tree shape and mathematical meaning."""

    def __init__(self, parser=None):
        self.parser = parser or MathExpressionParser()

    def _tree_label(self, node):
        """Return a stable label for one SymPy node in tree comparison."""
        if getattr(node, "is_Symbol", False):
            return f"Symbol:{node}"
        if getattr(node, "is_Number", False):
            return f"Number:{node}"
        return type(node).__name__


    def _tree_edit_distance(self, left, right):
        """Ordered recursive tree edit distance with unit insert/delete/rename costs."""
        memo = {}
        def distance(a, b):
            key = (a, b)
            if key in memo:
                return memo[key]
            ac, bc = list(a.args), list(b.args)
            dp = [[0] * (len(bc) + 1) for _ in range(len(ac) + 1)]
            for i in range(1, len(ac) + 1): dp[i][0] = i
            for j in range(1, len(bc) + 1): dp[0][j] = j
            for i in range(1, len(ac) + 1):
                for j in range(1, len(bc) + 1):
                    dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1,
                                   dp[i - 1][j - 1] + distance(ac[i - 1], bc[j - 1]))
            root_cost = self._tree_label(a) != self._tree_label(b)
            memo[key] = int(root_cost) + dp[-1][-1]
            return memo[key]
        return distance(left, right)


    def compare(self, reference, hypothesis):
        """Parse two LaTeX strings and compare their SymPy expression trees."""
        ref_expr = self.parser.parse(reference)
        hyp_expr = self.parser.parse(hypothesis)
        return self.compare_nodes(ref_expr, hyp_expr)


    def compare_nodes(self, ref_expr, hyp_expr):
        """Compare parsed expressions for AST identity and semantic equivalence."""
        exact = srepr(ref_expr) == srepr(hyp_expr)
        if getattr(ref_expr, "is_Relational", False) or getattr(hyp_expr, "is_Relational", False):
            equivalent = False
            if getattr(ref_expr, "is_Relational", False) and getattr(hyp_expr, "is_Relational", False):
                ref_op, hyp_op = ref_expr.rel_op, hyp_expr.rel_op
                same_sides = self._symbolic_equal(ref_expr.lhs, hyp_expr.lhs) and self._symbolic_equal(ref_expr.rhs, hyp_expr.rhs)
                swapped_sides = self._symbolic_equal(ref_expr.lhs, hyp_expr.rhs) and self._symbolic_equal(ref_expr.rhs, hyp_expr.lhs)
                inverse = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "=="}
                equivalent = (same_sides and ref_op == hyp_op) or (
                    swapped_sides and inverse.get(ref_op) == hyp_op
                )
        elif getattr(ref_expr, "is_Boolean", False) or getattr(hyp_expr, "is_Boolean", False):
            try:
                equivalent = simplify(Xor(ref_expr, hyp_expr)) is S.false
            except (TypeError, ValueError, NotImplementedError):
                equivalent = ref_expr == hyp_expr
        else:
            equivalent = self._symbolic_equal(ref_expr, hyp_expr)
        return {
            "ast_exact_match": exact,
            "tree_edit_distance": self._tree_edit_distance(ref_expr, hyp_expr),
            "symbolic_equivalence": equivalent,
            "sympy_reference": str(ref_expr),
            "sympy_ocr": str(hyp_expr),
        }


    def _symbolic_equal(self, left, right):
        """Compare scalar or set expressions without subtracting unlike types."""
        if left == right:
            return True
        if getattr(left, "is_Tuple", False) and getattr(right, "is_Tuple", False):
            return len(left) == len(right) and all(self._symbolic_equal(a, b) for a, b in zip(left, right))
        try:
            return bool(simplify(left - right) == 0)
        except (TypeError, ValueError, NotImplementedError):
            try:
                return bool(simplify(left.symmetric_difference(right)) is S.EmptySet)
            except (AttributeError, TypeError, ValueError, NotImplementedError):
                return False


class MathEvaluator:
    """Evaluate already aligned equations at text, AST, and semantic levels."""

    def __init__(self, extractor=None, parser=None, comparator=None):
        self.extractor = extractor or MathExpressionExtractor()
        self.parser = parser or MathExpressionParser()
        self.comparator = comparator or MathExpressionComparator(self.parser)

    def equation_record(self, reference, hypothesis, location, *, raw_or_normalized):
        result = {"location": location, "reference": reference, "ocr": hypothesis,
                  "comparison_variant": raw_or_normalized}
        result["textual_cer"] = self.mixed_cer(reference, hypothesis)
        try:
            ref_expr = self.parser.parse(reference)
            hyp_expr = self.parser.parse(hypothesis)
        except Exception as exc:  # unsupported commands and malformed expressions are visible in results
            error = f"{type(exc).__name__}: {exc}"
            result.update({"status": "parsing_failure", "parse_error": error[:500]})
            return result
        try:
            comparison = self.comparator.compare_nodes(ref_expr, hyp_expr)
        except Exception as exc:
            result.update({"status": "symbolic_comparison_failure", "comparison_error": f"{type(exc).__name__}: {exc}"})
            return result
        result.update(comparison)
        result["status"] = "expression_error" if not result["symbolic_equivalence"] else "matched"
        return result


    def mixed_cer(self, reference, hypothesis):
        """Character CER for raw LaTeX expression strings (whitespace ignored)."""
        ref = [{"token": c, "category": "math"} for c in str(reference) if not c.isspace()]
        hyp = [{"token": c, "category": "math"} for c in str(hypothesis) if not c.isspace()]
        edits, distance, length = edit_alignment(ref, hyp)
        return {"reference_characters": length, "errors": distance,
                "cer": round(distance / length, 6) if length else (0.0 if not hyp else None),
                "substitutions": sum(e["operation"] == "substitution" for e in edits),
                "insertions": sum(e["operation"] == "insertion" for e in edits),
                "deletions": sum(e["operation"] == "deletion" for e in edits)}


    def _evaluate_expression_lists(self, reference, hypothesis, location, variant, equation_type):
        """Pair equations by order and score each pair or missing/extra item."""
        records = []
        paired = min(len(reference), len(hypothesis))
        for index in range(paired):
            record = self.equation_record(
                reference[index]["expression"],
                hypothesis[index]["expression"],
                f"{location}.equation[{index + 1}]",
                raw_or_normalized=variant,
            )
            record["equation_type"] = equation_type
            records.append(record)
        for index in range(paired, len(reference)):
            records.append({"location": f"{location}.equation[{index + 1}]", "equation_type": equation_type, "status": "missing_equation",
                            "penalty": 1, "reference": reference[index]["expression"], "ocr": None})
        for index in range(paired, len(hypothesis)):
            records.append({"location": f"{location}.equation[{index + 1}]", "equation_type": equation_type, "status": "extra_equation",
                            "penalty": 1, "reference": None, "ocr": hypothesis[index]["expression"]})
        return records


    def evaluate(self, rows, *, variant):
        """Evaluate aligned equations using the configured math services."""
        equations = []
        has_equation_units = any(
            row.get("unit_type") in {"inline_equation", "display_equation"}
            for row in rows
        )
        for index, row in enumerate(rows):
            kind = row.get("unit_type")
            location = row.get("gold_unit_id") or row.get("ocr_unit_id") or f"row[{index + 1}]"
            if kind in {"figure", "table", "table_cell"}:
                continue
            # Equation units carry source IDs and prevent them being counted
            # again inside their parent text unit.
            if kind in {"inline_equation", "display_equation"}:
                delimiter = "$$" if kind == "display_equation" else "$"
                ref = [{"delimiter": delimiter, "expression": row.get("gold_text") or ""}] if row.get("gold_unit_id") else []
                hyp = [{"delimiter": delimiter, "expression": row.get("ocr_text") or ""}] if row.get("ocr_unit_id") else []
            elif has_equation_units:
                continue
            else:
                ref = self.extractor.extract(row.get("gold_text"), inline_only=True) if row.get("gold_unit_id") else []
                hyp = self.extractor.extract(row.get("ocr_text"), inline_only=True) if row.get("ocr_unit_id") else []
            if not ref and not hyp:
                continue
            records = self._evaluate_expression_lists(
                ref, hyp, location, variant,
                equation_type="display_equation" if kind == "display_equation" else "inline_equation",
            )
            for record in records:
                record["ocr_unit_id"] = row.get("ocr_unit_id") if kind in {"inline_equation", "display_equation"} else None
                record["gold_unit_id"] = row.get("gold_unit_id") if kind in {"inline_equation", "display_equation"} else None
                record["ocr_parent_unit_id"] = row.get("ocr_parent_id")
                record["gold_parent_unit_id"] = row.get("gold_parent_id")
            equations.extend(records)

        counts = Counter(record["status"] for record in equations)
        parse_failures = [record for record in equations if record["status"] == "parsing_failure"]
        paired = [record for record in equations if record["status"] in {"matched", "expression_error", "parsing_failure", "symbolic_comparison_failure"}]
        compared = [record for record in equations if record["status"] in {"matched", "expression_error"}]
        text_ref = sum(record["textual_cer"]["reference_characters"] for record in paired)
        text_errors = sum(record["textual_cer"]["errors"] for record in paired)
        ast_exact = sum(record["ast_exact_match"] for record in compared)
        tree_distance = [record["tree_edit_distance"] for record in compared]
        semantic_equal = sum(record["symbolic_equivalence"] for record in compared)
        applicable = bool(equations)
        return {
            "applicable": applicable,
            "status": "evaluated" if applicable else "N/A",
            "comparison_variant": variant,
            "parser_strategy": "SymPy Lark LaTeX parser first, then strict ANTLR fallback; normalizes common accents, spacing, bold/roman styles, fractions, square roots, finite sets, set membership, and intervals.",
            "alignment": "uses existing post-alignment unit pairs; equations pair by order within each aligned unit",
            "counts": {key: counts[key] for key in ("matched", "expression_error", "missing_equation", "extra_equation", "parsing_failure", "symbolic_comparison_failure")},
            "penalty_count": counts["missing_equation"] + counts["extra_equation"],
            "textual_comparison": {
                "metric": "raw LaTeX character CER, whitespace ignored; computed independently for each variant",
                "equations_compared": len(paired), "reference_characters": text_ref,
                "errors": text_errors, "cer": round(text_errors / text_ref, 6) if text_ref else None,
            },
            "structural_comparison": {
                "metric": "SymPy AST exact match and ordered tree edit distance",
                "equations_compared": len(compared), "ast_exact_matches": ast_exact,
                "ast_exact_match_rate": round(ast_exact / len(compared), 6) if compared else None,
                "mean_tree_edit_distance": round(sum(tree_distance) / len(tree_distance), 6) if tree_distance else None,
            },
            "semantic_comparison": {
                "metric": "SymPy simplified expression equality; relational sides/operators checked for equivalent or reversed inequalities; symbols unconstrained",
                "equations_compared": len(compared), "symbolically_equivalent": semantic_equal,
                "equivalence_rate": round(semantic_equal / len(compared), 6) if compared else None,
            },
            "parsing_failures": parse_failures,
            "equations": equations,
            "rules": "SymPy parses expressions; expressions are equivalent when simplify(reference - OCR) == 0; equalities and inequalities compare both sides and allow side reversal with the corresponding inverse relation. Symbols are unconstrained. Unsupported or malformed LaTeX remains a parsing failure.",
        }


def main(input_path: Path, output_path: Path) -> Path:
    """Evaluate aligned math from JSON and write the report."""
    source, destination = Path(input_path), Path(output_path)
    data = json.loads(source.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else data["rows"]
    variant = "raw" if isinstance(data, list) else data.get("variant", "raw")
    report = MathEvaluator().evaluate(rows, variant=variant)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination


# Compatibility functions delegate to the focused services above.
def math_expressions(text, *, inline_only=False):
    return MathExpressionExtractor().extract(text, inline_only=inline_only)


def _split_top_level(text, separator):
    return MathExpressionParser().split_top_level(text, separator)


def _normalize_latex(expression):
    return MathExpressionParser().normalize(expression)


def _parse_finite_set(value):
    return MathExpressionParser().parse_finite_set(value)


def _parse_expression(expression):
    return MathExpressionParser().parse(expression)


def _tree_label(node):
    return MathExpressionComparator()._tree_label(node)


def _tree_edit_distance(left, right):
    return MathExpressionComparator()._tree_edit_distance(left, right)


def _compare_expressions(reference, hypothesis):
    return MathExpressionComparator().compare(reference, hypothesis)


def _compare_expression_nodes(reference, hypothesis):
    return MathExpressionComparator().compare_nodes(reference, hypothesis)


def _symbolic_equal(left, right):
    return MathExpressionComparator()._symbolic_equal(left, right)


def _equation_record(reference, hypothesis, location, *, raw_or_normalized,
                     parser=None, comparator=None):
    evaluator = MathEvaluator(parser=parser, comparator=comparator)
    return evaluator.equation_record(reference, hypothesis, location,
                                     raw_or_normalized=raw_or_normalized)


def mixed_cer(reference, hypothesis):
    return MathEvaluator().mixed_cer(reference, hypothesis)


def _evaluate_expression_lists(reference, hypothesis, location, variant, equation_type,
                               parser=None, comparator=None):
    evaluator = MathEvaluator(parser=parser, comparator=comparator)
    return evaluator._evaluate_expression_lists(
        reference, hypothesis, location, variant, equation_type
    )


def _evaluate_math_rows(rows, *, variant, extractor, parser, comparator):
    evaluator = MathEvaluator(extractor=extractor, parser=parser, comparator=comparator)
    return evaluator.evaluate(rows, variant=variant)


def multi_level_math_evaluation(rows, *, variant):
    """Compatibility API for the class-based mathematical evaluator."""
    return MathEvaluator().evaluate(rows, variant=variant)
