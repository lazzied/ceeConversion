"""Align exam questions, report structural errors, and write JSON results."""

from __future__ import annotations
import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from paper_OOP.alignment_core import matching_stage, similarity
from paper_OOP.structural_error_detector import StructuralErrorDetector
from paper_OOP.unit_extraction import document_units, flatten_questions

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ALIGNMENT_PATH = PROJECT_ROOT / "paper/results/reports/alignment_results.json"
DEFAULT_STRUCTURE_PATH = PROJECT_ROOT / "paper/results/reports/structure_results.json"
SIMILARITY_BACKEND = "difflib.SequenceMatcher"


def _similarity(left, right):
    """Return a normalized string similarity score from zero to one."""
    return similarity(left, right, backend="difflib.SequenceMatcher")


def _comparison_method(left, right):
    """Describe whether two strings match exactly, after cleanup, or fuzzily."""
    return matching_stage(left, right)


class OrderedQuestionAligner:
    """Pair OCR and reference questions in reading order with number fallback."""

    def __init__(self, min_similarity=0.35, gap_penalty=-0.35):
        self.min_similarity = min_similarity
        self.gap_penalty = gap_penalty

    def align(self, ocr_questions, reference_questions):
        """Return matched, OCR-only, and reference-only question records."""
        operations = self._align_in_order(ocr_questions, reference_questions)
        pairs, unmatched_ocr, unmatched_reference = [], [], []
        for operation, ocr_index, reference_index in operations:
            if operation == "match":
                pairs.append(self._pair(
                    ocr_questions, reference_questions, ocr_index, reference_index,
                    "sequence_fuzzy",
                ))
            elif operation == "left_only":
                unmatched_ocr.append(ocr_index)
            else:
                unmatched_reference.append(reference_index)

        self._recover_same_number_pairs(
            pairs, unmatched_ocr, unmatched_reference,
            ocr_questions, reference_questions,
        )
        pairs.extend(self._unmatched_rows("ocr_only", unmatched_ocr))
        pairs.extend(self._unmatched_rows("gold_only", unmatched_reference))
        pairs.sort(key=self._reading_order_key)
        return pairs

    def _align_in_order(self, ocr_questions, reference_questions):
        """Use dynamic programming to align two ordered question lists."""
        n, m = len(ocr_questions), len(reference_questions)
        scores = [[0.0] * (m + 1) for _ in range(n + 1)]
        steps = [[None] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            scores[i][0], steps[i][0] = i * self.gap_penalty, "left_only"
        for j in range(1, m + 1):
            scores[0][j], steps[0][j] = j * self.gap_penalty, "right_only"
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                match_score = self._question_score(ocr_questions[i - 1], reference_questions[j - 1])
                match = scores[i - 1][j - 1] + (
                    2 * match_score - 1 if match_score >= self.min_similarity else -1.0
                )
                left_only = scores[i - 1][j] + self.gap_penalty
                right_only = scores[i][j - 1] + self.gap_penalty
                best = max(match, left_only, right_only)
                scores[i][j] = best
                steps[i][j] = (
                    "match" if best == match
                    else "left_only" if best == left_only
                    else "right_only"
                )
        result, i, j = [], n, m
        while i or j:
            operation = steps[i][j]
            if operation == "match":
                result.append((operation, i - 1, j - 1))
                i, j = i - 1, j - 1
            elif operation == "left_only":
                result.append((operation, i - 1, None))
                i -= 1
            else:
                result.append((operation, None, j - 1))
                j -= 1
        return list(reversed(result))

    def _question_score(self, ocr, reference):
        """Compare question stems and give equal printed numbers a small bonus."""
        ocr_text, reference_text = ocr.get("stem", ""), reference.get("stem", "")
        stage = _comparison_method(ocr_text, reference_text)
        score = 1.0 if stage in {"exact_text", "normalized_text"} else _similarity(ocr_text, reference_text)
        if ocr.get("number") == reference.get("number"):
            score = min(1.0, score + 0.12)
        return score

    def _pair(self, ocr_questions, reference_questions, ocr_index, reference_index, method):
        """Build one paired question result with number and method metadata."""
        ocr, reference = ocr_questions[ocr_index], reference_questions[reference_index]
        return {
            "operation": "match",
            "ocr_index": ocr_index,
            "gold_index": reference_index,
            "similarity": _similarity(ocr.get("stem", ""), reference.get("stem", "")),
            "match_method": method,
            "used_parent_fallback": False,
            "comparison_method": _comparison_method(ocr.get("stem", ""), reference.get("stem", "")),
        }

    def _recover_same_number_pairs(self, pairs, unmatched_ocr, unmatched_reference,
                                   ocr_questions, reference_questions):
        """Recover skipped pairs only when question numbers and text support it."""
        for ocr_index in list(unmatched_ocr):
            candidates = [
                ref_index for ref_index in unmatched_reference
                if ocr_questions[ocr_index].get("number") == reference_questions[ref_index].get("number")
                and _similarity(
                    ocr_questions[ocr_index].get("stem", ""),
                    reference_questions[ref_index].get("stem", ""),
                ) >= self.min_similarity
            ]
            if not candidates:
                continue
            reference_index = max(candidates, key=lambda ref_index: _similarity(
                ocr_questions[ocr_index].get("stem", ""),
                reference_questions[ref_index].get("stem", ""),
            ))
            pairs.append(self._pair(
                ocr_questions, reference_questions, ocr_index, reference_index,
                "question_number_fallback",
            ))
            unmatched_ocr.remove(ocr_index)
            unmatched_reference.remove(reference_index)

    @staticmethod
    def _unmatched_rows(operation, indexes):
        """Build rows for questions that have no counterpart."""
        return [
            {
                "operation": operation,
                "ocr_index": index if operation == "ocr_only" else None,
                "gold_index": index if operation == "gold_only" else None,
                "similarity": 0.0,
                "match_method": "unmatched",
                "used_parent_fallback": False,
                "comparison_method": "unmatched",
            }
            for index in indexes
        ]

    @staticmethod
    def _reading_order_key(pair):
        """Sort pairs by their earliest available source position."""
        ocr_index = pair["ocr_index"] if pair["ocr_index"] is not None else 10**9
        ref_index = pair["gold_index"] if pair["gold_index"] is not None else 10**9
        return min(ocr_index, ref_index), ocr_index


class ChildUnitSummary:
    """Summarize matching methods used for units beneath a question."""

    def summarize(self, ocr_question_id, reference_question_id, ocr_groups, reference_groups):
        """Return method counts and fallback evidence for paired questions."""
        ocr_group = ocr_groups.get(ocr_question_id, {})
        reference_group = reference_groups.get(reference_question_id, {})
        ocr_units = self._children(ocr_group)
        reference_units = self._children(reference_group)
        methods, comparisons = Counter(), Counter()
        fallbacks = []
        kinds = sorted({unit.get("unit_type") for unit in ocr_units + reference_units})
        for kind in kinds:
            left = [unit for unit in ocr_units if unit.get("unit_type") == kind]
            right = [unit for unit in reference_units if unit.get("unit_type") == kind]
            matcher = SequenceMatcher(
                a=[(unit.get("label", ""), unit.get("text", "")) for unit in left],
                b=[(unit.get("label", ""), unit.get("text", "")) for unit in right],
                autojunk=False,
            )
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag in {"equal", "replace"}:
                    paired = min(i2 - i1, j2 - j1)
                    for offset in range(paired):
                        ocr_unit, reference_unit = left[i1 + offset], right[j1 + offset]
                        ocr_label, ref_label = ocr_unit.get("label"), reference_unit.get("label")
                        method = "label" if ocr_label and ocr_label == ref_label else "sequence_fuzzy"
                        methods[method] += 1
                        comparisons[_comparison_method(ocr_unit.get("text"), reference_unit.get("text"))] += 1
                    methods["unmatched"] += (i2 - i1 - paired) + (j2 - j1 - paired)
                else:
                    methods["unmatched"] += (i2 - i1) + (j2 - j1)
        return dict(sorted(methods.items())), dict(sorted(comparisons.items())), fallbacks

    @staticmethod
    def _children(group):
        """Flatten only subquestions, equations, and content units."""
        if not group:
            return []
        return [
            *group.get("sub_questions", []),
            *group.get("display_equations", []),
            *group.get("content_units", []),
        ]


class StructureAlignmentService:
    """Build question similarity rows and structural findings for two exams."""

    def __init__(self, question_aligner=None, error_detector=None, child_summary=None):
        self.question_aligner = question_aligner or OrderedQuestionAligner()
        self.error_detector = error_detector or StructuralErrorDetector()
        self.child_summary = child_summary or ChildUnitSummary()

    def compare(self, ocr_document, reference_document):
        """Return similarity rows and structure-error groups without writing files."""
        ocr_questions = flatten_questions(ocr_document)
        reference_questions = flatten_questions(reference_document)
        pairs = self.question_aligner.align(ocr_questions, reference_questions)
        _, ocr_groups = document_units(ocr_document)
        _, reference_groups = document_units(reference_document)
        similarities, structures = [], []

        for pair in pairs:
            ocr = ocr_questions[pair["ocr_index"]] if pair["ocr_index"] is not None else None
            reference = reference_questions[pair["gold_index"]] if pair["gold_index"] is not None else None
            child_methods, child_comparisons, child_fallbacks = self.child_summary.summarize(
                ocr.get("_unit_id") if ocr else "",
                reference.get("_unit_id") if reference else "",
                ocr_groups,
                reference_groups,
            )
            similarity_row = self._similarity_row(pair, ocr, reference, child_methods, child_comparisons, child_fallbacks)
            similarities.append(similarity_row)
            errors = self._errors_for_pair(pair, ocr, reference)
            if errors:
                structures.append(self._structure_row(pair, ocr, reference, errors))
        return similarities, structures

    @staticmethod
    def _similarity_row(pair, ocr, reference, child_methods, child_comparisons, fallbacks):
        """Serialize one question match for the alignment report."""
        ocr_number = ocr.get("number") if ocr else None
        reference_number = reference.get("number") if reference else None
        return {
            "ocr_question": ocr_number,
            "reference_question": reference_number,
            "ocr_question_number": ocr_number,
            "reference_question_number": reference_number,
            "question_number_match": ocr_number == reference_number if ocr and reference else None,
            "ocr_ordinal": ocr.get("_ordinal") if ocr else None,
            "reference_ordinal": reference.get("_ordinal") if reference else None,
            "similarity": _question_similarity(ocr, reference) if ocr and reference else 0.0,
            "match_method": pair["match_method"],
            "comparison_method": pair.get("comparison_method", pair["match_method"]),
            "unit_match_methods": child_methods,
            "unit_comparison_methods": child_comparisons,
            "used_parent_fallback": pair["used_parent_fallback"] or bool(fallbacks),
            "parent_fallback_units": fallbacks,
            "similarity_backend": SIMILARITY_BACKEND,
        }

    def _errors_for_pair(self, pair, ocr, reference):
        """Select a missing/extra question finding or compare paired structure."""
        if pair["operation"] == "ocr_only":
            return [{"type": "extra_question_in_ocr", "location": "question", "detail": {"ocr_number": ocr.get("number")}}]
        if pair["operation"] == "gold_only":
            return [{"type": "question_missing_in_ocr", "location": "question", "detail": {"reference_number": reference.get("number")}}]
        return self.error_detector.detect(ocr, reference)

    @staticmethod
    def _structure_row(pair, ocr, reference, errors):
        """Serialize one question's structural findings."""
        return {
            "ocr_question": ocr.get("number") if ocr else None,
            "reference_question": reference.get("number") if reference else None,
            "ocr_question_number": ocr.get("number") if ocr else None,
            "reference_question_number": reference.get("number") if reference else None,
            "ocr_ordinal": ocr.get("_ordinal") if ocr else None,
            "reference_ordinal": reference.get("_ordinal") if reference else None,
            "match_method": pair["match_method"],
            "comparison_method": pair.get("comparison_method", pair["match_method"]),
            "used_parent_fallback": pair["used_parent_fallback"],
            "errors": errors,
        }


class StructureReportWriter:
    """Persist alignment and structural findings as formatted JSON."""

    def __init__(self, service=None):
        self.service = service or StructureAlignmentService()

    def write(self, ocr_path, reference_path, alignment_path=DEFAULT_ALIGNMENT_PATH,
              structure_path=DEFAULT_STRUCTURE_PATH):
        """Load two segmentation files, write both reports, and return them."""
        ocr_document = load_segmentation(ocr_path)
        reference_document = load_segmentation(reference_path)
        similarities, questions = self.service.compare(ocr_document, reference_document)
        alignment_path, structure_path = Path(alignment_path), Path(structure_path)
        self._write_json(alignment_path, similarities)
        counts = Counter(error["type"] for row in questions for error in row["errors"])
        report = {
            "question_pair_count": len(similarities),
            "error_counts": dict(sorted(counts.items())),
            "questions": questions,
        }
        self._write_json(structure_path, report)
        return similarities, report

    @staticmethod
    def _write_json(path, value):
        """Create the parent folder and write one UTF-8 JSON document."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _question_similarity(ocr_question, reference_question):
    """Compare full question content while representing media consistently."""
    def view(question):
        parts = [str(question.get("stem", ""))]
        for block in question.get("blocks", []):
            kind = block.get("kind")
            content = (
                "<FIGURE>" if kind == "figure" or block.get("figure")
                else "<TABLE>" if kind == "table"
                else str(block.get("text", ""))
            )
            parts.append(f"<{kind}:{block.get('label', '')}>{content}")
        return " ".join(parts)
    return round(_similarity(view(ocr_question), view(reference_question)), 4)


def load_segmentation(path):
    """Read a saved segmentation JSON document."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def question_alignment_score(ocr_question, reference_question):
    """Return stem similarity and a bounded number-adjusted score."""
    stem_score = _similarity(ocr_question.get("stem", ""), reference_question.get("stem", ""))
    bonus = 0.45 if ocr_question.get("number") == reference_question.get("number") else -0.15
    return stem_score, max(0.0, min(1.0, stem_score + bonus / 2))


def align_questions(ocr_questions, reference_questions, *, min_similarity=0.35):
    """Compatibility tuple form of the question matcher."""
    pairs = OrderedQuestionAligner(min_similarity=min_similarity).align(ocr_questions, reference_questions)
    return [
        ("match", pair["ocr_index"], pair["gold_index"])
        if pair["operation"] == "match"
        else ("left_only", pair["ocr_index"], None)
        if pair["operation"] == "ocr_only"
        else ("right_only", None, pair["gold_index"])
        for pair in pairs
    ]


def detect_structure_errors(ocr_question, reference_question):
    """Compatibility function for the focused structural error detector."""
    return StructuralErrorDetector().detect(ocr_question, reference_question)


def run_alignment(ocr_path, reference_path, *, min_similarity=0.35):
    """Return question similarity rows without writing report files."""
    ocr_document = load_segmentation(ocr_path)
    reference_document = load_segmentation(reference_path)
    service = StructureAlignmentService(
        question_aligner=OrderedQuestionAligner(min_similarity=min_similarity)
    )
    return service.compare(ocr_document, reference_document)[0]


def write_reports(ocr_path, reference_path,
                  alignment_path=DEFAULT_ALIGNMENT_PATH,
                  structure_path=DEFAULT_STRUCTURE_PATH, *, min_similarity=0.35):
    """Compatibility entry point that writes the two established JSON reports."""
    service = StructureAlignmentService(
        question_aligner=OrderedQuestionAligner(min_similarity=min_similarity)
    )
    return StructureReportWriter(service).write(
        ocr_path, reference_path, alignment_path, structure_path
    )


def main(ocr_segmentation_path=PROJECT_ROOT / "paper/results/segmentations/ocr/normalized.json",
         reference_segmentation_path=PROJECT_ROOT / "paper/results/segmentations/reference/normalized.json",
         alignment_output_path=DEFAULT_ALIGNMENT_PATH,
         structure_output_path=DEFAULT_STRUCTURE_PATH, *, min_similarity=0.35):
    """Write the structural reports from editable input and output paths."""
    similarities, report = write_reports(
        ocr_segmentation_path,
        reference_segmentation_path,
        alignment_output_path,
        structure_output_path,
        min_similarity=min_similarity,
    )
    print(
        f"Wrote {len(similarities)} similarity rows and "
        f"{sum(report['error_counts'].values())} structural findings"
    )
    return similarities, report


if __name__ == "__main__":
    main()
