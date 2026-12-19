"""Compare aligned OCR units and produce token/character error reports."""

from __future__ import annotations
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from paper.utility.fuzzy_matching import SIMILARITY_BACKEND
from paper.dataclasses import (
    AlignmentEdit, AlignmentResult, SequenceRecord, UnitComparison,
)
from paper.utility.edit_distance import edit_alignment as shared_edit_alignment
from paper.utility.tokenizer import UnitSequenceFactory


class AlignmentEditEngine:
    """Adapt the shared edit alignment utility to the typed result API."""

    def align(self, reference, hypothesis, *, include_matches=False) -> AlignmentResult:
        """Align gold and OCR sequences and return their edit path and counts.

        ``reference`` and ``hypothesis`` contain ``SequenceRecord`` objects or
        token/category dictionaries. The result's distance counts only changes;
        ``reference_length`` is the gold sequence length. Set ``include_matches``
        when a full step-by-step token alignment is needed, otherwise only edits
        are returned.
        """
        reference = [_record(item).to_dict() for item in reference]
        hypothesis = [_record(item).to_dict() for item in hypothesis]
        edits, distance, reference_length = shared_edit_alignment(
            reference, hypothesis, include_matches=include_matches
        )
        return AlignmentResult(
            [AlignmentEdit(**edit) for edit in edits], distance, reference_length
        )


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
    """Compare pre-matched units and summarize their raw token edits."""

    def __init__(self, comparator=None):
        """Configure the unit-content comparator."""
        self.comparator = comparator or UnitContentComparator()

    def compare(self, rows: list[dict]) -> dict:
        """Compare existing matches and return raw edits with their unit context."""
        text_rows = [row for row in rows if row.get("unit_type") not in {"inline_equation", "display_equation"}]
        self.comparator.compare_rows(text_rows)
        errors = []
        for row in rows:
            # Equations are compared as complete expressions by the math
            # evaluator. Tokenizing them here duplicates a single equation
            # difference as many ordinary edit candidates.
            if row.get("unit_type") in {"inline_equation", "display_equation"}:
                row["token_alignment"] = []
                row["token_errors"] = []
                continue
            path = row.get("token_alignment", [])
            ocr_records = self.comparator.sequence_builder.token_records(
                {"unit_type": row["unit_type"], "text": row.get("ocr_text", "")}
            ) if row.get("ocr_unit_id") else []
            gold_records = self.comparator.sequence_builder.token_records(
                {"unit_type": row["unit_type"], "text": row.get("gold_text", "")}
            ) if row.get("gold_unit_id") else []
            for error in row.get("token_errors", []):
                path_index = next((
                    index for index, item in enumerate(path)
                    if item.get("operation") == error.get("operation")
                    and item.get("gold_index") == error.get("gold_index")
                    and item.get("ocr_index") == error.get("ocr_index")
                ), None)
                preceding = path[:path_index] if path_index is not None else []
                gold_cursor = sum(item.get("gold") is not None for item in preceding)
                ocr_cursor = sum(item.get("ocr") is not None for item in preceding)
                gold_context = _render_context(
                    gold_records, error.get("gold_index"), gold_cursor
                )
                ocr_context = _render_context(
                    ocr_records, error.get("ocr_index"), ocr_cursor
                )
                errors.append({
                    **error,
                    "gold_context": gold_context,
                    "ocr_context": ocr_context,
                    "ocr_unit_id": row.get("ocr_unit_id"),
                    "gold_unit_id": row.get("gold_unit_id"),
                    "match_method": row.get("match_method"),
                    "used_parent_fallback": row.get("used_parent_fallback", False),
                    "excluded": row.get("excluded", False),
                })
        methods = Counter(row["match_method"] for row in rows)
        comparisons = Counter(row.get("comparison_method", "unknown") for row in rows)
        return {
            "unit_pair_count": len(rows), "similarity_backend": SIMILARITY_BACKEND,
            "excluded": ExcludedUnitSummary.from_rows(rows).to_dict(),
            "match_method_counts": dict(sorted(methods.items())),
            "comparison_method_counts": dict(sorted(comparisons.items())),
            "error_count": len(errors), "errors": errors, "unit_alignments": rows,
        }


def _render_context(records, token_index, insertion_cursor, width=10):
    """Render a one-line context window centered on the changed token or gap."""
    center = token_index if token_index is not None else insertion_cursor
    start = max(0, center - width)
    end = min(len(records), center + width + (token_index is not None))
    selected = records[start:end]
    rendered = ""
    previous_category = None
    for record in selected:
        if previous_category == record.category == "latin_text":
            rendered += " "
        rendered += record.token
        previous_category = record.category
    return rendered


def _record(item):
    """Convert a sequence-record mapping to the shared immutable record type."""
    return item if isinstance(item, SequenceRecord) else SequenceRecord(item["token"], item.get("category"))


def run_token_alignment(rows: list[dict]) -> dict:
    """Compare pre-matched units and produce the token-alignment report."""
    return ContentAlignmentService().compare(rows)


def write_jsonl(path, rows):
    """Compatibility wrapper for UTF-8 JSONL output."""
    return AlignmentReportWriter().write_jsonl(path, rows)


def write_report(rows,
                 output_path="paper/results/reports/token_alignment_results.json"):
    """Compare pre-matched units, write the report, and return it."""
    report = run_token_alignment(rows)
    AlignmentReportWriter().write_report(Path(output_path), report)
    return report


def main(input_path: Path, output_path: Path) -> Path:
    """Read matched-unit rows and write only the findings summary."""
    source, destination = Path(input_path), Path(output_path)
    rows = json.loads(source.read_text(encoding="utf-8"))
    report = run_token_alignment(rows)
    summary = {
        key: report[key]
        for key in (
            "unit_pair_count",
            "similarity_backend",
            "excluded",
            "match_method_counts",
            "comparison_method_counts",
            "error_count",
        )
    }
    AlignmentReportWriter().write_report(destination, summary)
    return destination
