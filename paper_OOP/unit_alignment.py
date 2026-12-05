"""Compare aligned OCR units and produce token/character error reports."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from paper_OOP.alignment_core import SIMILARITY_BACKEND, align_questions
from paper_OOP.error_taxonomy import ErrorClassifier, LabeledAlignmentError
from paper_OOP.dataclasses import (
    AlignmentEdit, AlignmentResult, SequenceRecord, UnitComparison,
)
from paper_OOP.unit_extraction import document_units
from paper_OOP.unit_matching import UnitAligner, align_documents
from paper_OOP.tokenizer import UnitSequenceFactory


class AlignmentEditEngine:
    """
    Implements Levenshtein-style sequence edit alignment.


    Compare two ordered token/character lists with Levenshtein edit distance.

    The reference (gold) sequence is the left side and OCR is the hypothesis.
    Insertions, deletions, and substitutions each cost one; exact matches cost
    zero. The dynamic-programming path also gives the positions and values for
    every edit, which callers use for error reports.
    """

    def align(self, reference, hypothesis, *, include_matches=False) -> AlignmentResult:
        """Align gold and OCR sequences and return their edit path and counts.

        ``reference`` and ``hypothesis`` contain ``SequenceRecord`` objects or
        token/category dictionaries. The result's distance counts only changes;
        ``reference_length`` is the gold sequence length. Set ``include_matches``
        when a full step-by-step token alignment is needed, otherwise only edits
        are returned.
        """
        reference = [_record(item) for item in reference]
        hypothesis = [_record(item) for item in hypothesis]
        n, m = len(reference), len(hypothesis)
        costs = [[0] * (m + 1) for _ in range(n + 1)]
        steps = [[None] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            costs[i][0], steps[i][0] = i, "deletion"
        for j in range(1, m + 1):
            costs[0][j], steps[0][j] = j, "insertion"
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                same = reference[i - 1].token == hypothesis[j - 1].token
                choices = [
                    (costs[i - 1][j - 1] + (0 if same else 1), "match" if same else "substitution", 0),
                    (costs[i - 1][j] + 1, "deletion", 1),
                    (costs[i][j - 1] + 1, "insertion", 2),
                ]
                costs[i][j], steps[i][j] = min(choices, key=lambda item: (item[0], item[2]))[:2]
        edits = []
        i, j = n, m
        while i or j:
            operation = steps[i][j]
            if operation in {"match", "substitution"}:
                gold_item, ocr_item = reference[i - 1], hypothesis[j - 1]
                if operation != "match" or include_matches:
                    edits.append(AlignmentEdit(
                        operation, gold_item.category or ocr_item.category,
                        gold_item.token, ocr_item.token, i - 1, j - 1,
                    ))
                i -= 1
                j -= 1
            elif operation == "deletion":
                item = reference[i - 1]
                edits.append(AlignmentEdit(operation, item.category, item.token, None, i - 1, None))
                i -= 1
            else:
                item = hypothesis[j - 1]
                edits.append(AlignmentEdit(operation, item.category, None, item.token, None, j - 1))
                j -= 1
        return AlignmentResult(list(reversed(edits)), costs[n][m], n)


class UnitSequenceBuilder:
    """Turn extracted units into comparable token and character sequences.

    Prose is tokenized by the shared OCR tokenizer. Display-equation text is
    temporarily wrapped in dollar delimiters so it receives math-aware tokens.
    Figures and tables become single placeholders: matching evaluates their
    presence/path or table structure, not their rendered pixels here.
    """

    def __init__(self, sequence_factory=None):
        """Use a shared sequence factory or create the default tokenizer adapter."""
        self.sequence_factory = sequence_factory or UnitSequenceFactory()

    def token_records(self, unit: dict | None) -> list[SequenceRecord]:
        """Tokenize one unit, using stable placeholders for figures and tables.

        A missing unit produces an empty sequence, which lets the edit engine
        represent all tokens on the other side as insertions or deletions.
        """
        return self.sequence_factory.token_sequence(unit)

    def character_records(self, unit: dict | None) -> list[SequenceRecord]:
        """Create character-level records for CER-style edit comparisons.

        Uses the same figure/table placeholders as token comparison so those
        units are not accidentally treated as ordinary prose characters.
        """
        return self.sequence_factory.character_sequence(unit)


class UnitContentComparator:
    """Measure text differences for a pair of units already aligned by ID.

    This class does not decide which OCR unit corresponds to which gold unit.
    It uses the row's IDs to determine whether each side exists, then compares
    token sequences (including unchanged tokens) and character sequences
    (edits only), returning the counts and paths needed by downstream reports.
    """

    def __init__(self, sequence_builder=None, edit_engine=None):
        """Set the sequence and edit-distance services used for each comparison.

        Custom services can be injected for alternate tokenization or scoring;
        omitted services use the shared project implementations.
        """
        self.sequence_builder = sequence_builder or UnitSequenceBuilder()
        self.edit_engine = edit_engine or AlignmentEditEngine()

    def compare(self, row: dict) -> UnitComparison:
        """Compare one alignment row and return its token/character results.

        OCR and gold texts are made into unit records only when their IDs are
        present. This preserves correct insertion/deletion behavior for rows
        where one side has no corresponding unit.
        """
        ocr = ({"unit_type": row["unit_type"], "text": row.get("ocr_text")}
               if row.get("ocr_unit_id") else None)
        gold = ({"unit_type": row["unit_type"], "text": row.get("gold_text")}
                if row.get("gold_unit_id") else None)
        token_result = self.edit_engine.align(
            self.sequence_builder.token_records(gold), self.sequence_builder.token_records(ocr),
            include_matches=True,
        )
        token_path = [edit.to_dict() for edit in token_result.edits]
        token_errors = [edit for edit in token_path if edit["operation"] != "match"]
        char_result = self.edit_engine.align(
            self.sequence_builder.character_records(gold), self.sequence_builder.character_records(ocr),
        )
        return UnitComparison(
            token_path, token_errors,
            [e for e in token_errors if e["operation"] in {"insertion", "deletion"}],
            token_result.distance, token_result.reference_length,
            [edit.to_dict() for edit in char_result.edits],
            char_result.distance, char_result.reference_length,
        )

    def compare_rows(self, rows: list[dict]) -> list[dict]:
        """Compare every row, attach result fields, and return the same row list.

        Mutation is intentional for compatibility with the report pipeline,
        which adds labels and serializes these enriched alignment rows later.
        """
        for row in rows:
            row.update(self.compare(row).to_dict())
        return rows


class TokenAlignmentReporter:
    """Add classified errors to alignment rows and build global error totals."""

    def __init__(self, classifier=None):
        """Use a supplied classification policy or the standard policy."""
        self.classifier = classifier or ErrorClassifier()

    def label(self, rows: list[dict]) -> tuple[list[dict], dict[str, int]]:
        """Return flattened labeled errors and counts grouped by error class.

        Each row also receives its own ``labeled_errors`` list. Only edits from
        matched rows marked ``count_in_metrics`` contribute to the totals;
        excluded rows remain visible for review but do not affect the counts.
        """
        labeled, counts = [], Counter()
        for row in rows:
            row_errors = []
            for error in row.get("token_errors", []):
                kind = self.classifier.classify(error, row["unit_type"])
                item = LabeledAlignmentError.from_row(error, row, kind)
                row_errors.append(item)
                labeled.append(item)
                if row.get("count_in_metrics", True) and row.get("operation") == "match":
                    counts[kind] += 1
            row["labeled_errors"] = row_errors
        return labeled, dict(sorted(counts.items()))


@dataclass(frozen=True)
class ExcludedUnitSummary:
    """Count OCR/gold unit sides omitted from scoring and their share of all sides."""
    excluded_unit_count: int
    total_side_unit_count: int
    fraction: float

    @classmethod
    def from_rows(cls, rows: list[dict]) -> "ExcludedUnitSummary":
        """Calculate excluded and total side counts from enriched alignment rows.

        Each present OCR or gold ID counts as one side. Rows marked
        ``count_in_metrics=False`` are omitted from both numerator and denominator.
        """
        included = [row for row in rows if row.get("count_in_metrics", True)]
        total = sum(bool(row.get("ocr_unit_id")) + bool(row.get("gold_unit_id")) for row in included)
        excluded = sum(bool(row.get("ocr_unit_id")) + bool(row.get("gold_unit_id"))
                       for row in included if row.get("excluded"))
        return cls(excluded, total, round(excluded / total, 6) if total else 0.0)

    def to_dict(self):
        """Convert the typed counts to the legacy report's dictionary fields."""
        return {"excluded_unit_count": self.excluded_unit_count,
                "total_side_unit_count": self.total_side_unit_count, "fraction": self.fraction}


class QuestionAlignmentReader:
    """Build question-only rows for the question alignment report.

    This service delegates matching decisions to ``alignment_core`` and only
    reshapes its results into the report schema; it does not compare blocks or
    equation contents.
    """

    def align(self, ocr_document, gold_document, *, min_similarity=0.35):
        """Align question lists and return identity, score, and method details.

        Unmatched questions keep a null ID/number on the absent side, matching
        the existing report format.
        """
        ocr_questions, _ = document_units(ocr_document)
        gold_questions, _ = document_units(gold_document)
        rows = []
        for pair in align_questions(ocr_questions, gold_questions, min_similarity=min_similarity):
            ocr = ocr_questions[pair["ocr_index"]] if pair["ocr_index"] is not None else None
            gold = gold_questions[pair["gold_index"]] if pair["gold_index"] is not None else None
            rows.append({
                "ocr_question": ocr.get("number") if ocr else None,
                "gold_question": gold.get("number") if gold else None,
                "ocr_unit_id": ocr.get("_unit_id") if ocr else None,
                "gold_unit_id": gold.get("_unit_id") if gold else None,
                "similarity": round(pair["similarity"], 4), "operation": pair["operation"],
                "match_method": pair["match_method"],
                "comparison_method": pair.get("comparison_method", pair["match_method"]),
                "used_parent_fallback": pair["used_parent_fallback"],
                "similarity_backend": SIMILARITY_BACKEND,
            })
        return rows


class AlignmentReportWriter:
    """Handle file output separately from matching and comparison logic."""

    def write_jsonl(self, path: Path, rows: list[dict]) -> None:
        """Write each row on its own line as UTF-8 JSON.

        Parent directories are created automatically; row ordering is preserved.
        """
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    def write_report(self, path: Path, report: dict) -> None:
        """Write one complete report as readable UTF-8 JSON.

        Parent directories are created automatically and a trailing newline is
        added for command-line and version-control friendliness.
        """
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class ContentAlignmentService:
    """Run the end-to-end content comparison after unit matching.

    The service asks ``UnitAligner`` for pairs, compares each pair, labels the
    resulting edits, then aggregates exclusion and matching-method counts. It
    returns the same report keys used by the existing pipeline.
    """

    def __init__(self, unit_aligner=None, comparator=None, error_reporter=None):
        """Configure the three independent services used by the pipeline.

        Injecting these dependencies makes matching, comparison, or error
        labeling replaceable without changing report assembly.
        """
        self.unit_aligner = unit_aligner or UnitAligner()
        self.comparator = comparator or UnitContentComparator()
        self.error_reporter = error_reporter or TokenAlignmentReporter()

    def align(self, ocr_document, gold_document, *, min_similarity=0.35) -> dict:
        """Align, compare, classify, and summarize two parsed exam documents.

        ``min_similarity`` is passed to unit matching. The returned mapping
        contains a document summary, excluded-side rate, method counts, global
        labeled errors, and the enriched per-unit alignment rows.
        """
        rows = self.unit_aligner.align(ocr_document, gold_document, min_similarity=min_similarity)
        self.comparator.compare_rows(rows)
        errors, error_counts = self.error_reporter.label(rows)
        methods = Counter(row["match_method"] for row in rows)
        comparisons = Counter(row.get("comparison_method", "unknown") for row in rows)
        return {
            "unit_pair_count": len(rows), "similarity_backend": SIMILARITY_BACKEND,
            "excluded": ExcludedUnitSummary.from_rows(rows).to_dict(),
            "match_method_counts": dict(sorted(methods.items())),
            "comparison_method_counts": dict(sorted(comparisons.items())),
            "error_counts": error_counts, "errors": errors, "unit_alignments": rows,
        }


def _records(records):
    """Convert typed sequence records back to the legacy tuple-shaped edit API."""
    return [_record(item).to_dict() for item in records]


def _record(item):
    """Convert a sequence-record mapping to the shared immutable record type."""
    return item if isinstance(item, SequenceRecord) else SequenceRecord(item["token"], item.get("category"))


def edit_alignment(reference, hypothesis, *, include_matches=False):
    """Compatibility wrapper returning ``(edits, distance, reference_length)``."""
    result = AlignmentEditEngine().align(reference, hypothesis, include_matches=include_matches)
    return [edit.to_dict() for edit in result.edits], result.distance, result.reference_length


def compare_unit_content(rows):
    """Compatibility wrapper that adds token and character comparisons in place."""
    return UnitContentComparator().compare_rows(rows)


def classify_token_error(error, unit_type):
    """Compatibility wrapper for the default token-error classifier."""
    return ErrorClassifier().classify(error, unit_type)


def label_unit_errors(rows):
    """Compatibility wrapper returning flattened labels and class counts."""
    return TokenAlignmentReporter().label(rows)


def excluded_fraction(rows):
    """Compatibility wrapper returning excluded-side counts and fraction."""
    return ExcludedUnitSummary.from_rows(rows).to_dict()


def question_alignment_rows(ocr_document, gold_document, *, min_similarity=0.35):
    """Compatibility wrapper for question-level alignment rows."""
    return QuestionAlignmentReader().align(ocr_document, gold_document, min_similarity=min_similarity)


def run_token_alignment(ocr_document, gold_document, *, min_similarity=0.35):
    """Compatibility API for the complete unit comparison and reporting pipeline."""
    return ContentAlignmentService().align(ocr_document, gold_document, min_similarity=min_similarity)


def write_jsonl(path, rows):
    """Compatibility wrapper for UTF-8 JSONL output."""
    return AlignmentReportWriter().write_jsonl(path, rows)


def write_report(ocr_document, gold_document,
                 output_path="paper/results/reports/token_alignment_results.json", *, min_similarity=0.35):
    """Run content alignment, write its report, and return that report."""
    report = run_token_alignment(ocr_document, gold_document, min_similarity=min_similarity)
    AlignmentReportWriter().write_report(Path(output_path), report)
    return report
