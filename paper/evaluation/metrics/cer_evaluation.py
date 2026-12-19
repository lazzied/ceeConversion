"""Character-level evaluation for aligned prose units."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import unicodedata

from paper.utility.tokenizer import CJK_CHAR, MathSpanExtractor
from ...utility.edit_distance import edit_alignment
from ...unit_extraction import unit_lookup

_MATH_SPANS = MathSpanExtractor()


def _text_script_records(text):
    """Collect CJK and Latin letters outside recognized math spans."""
    source = str(text or "")
    result, cursor = [], 0
    for span in _MATH_SPANS.extract(source):
        result.extend(_script_chars(source[cursor:span.start]))
        cursor = span.end
    result.extend(_script_chars(source[cursor:]))
    return result


def _script_chars(text):
    """Convert eligible CJK and Latin characters into categorized records."""
    result = []
    for char in text:
        if CJK_CHAR.fullmatch(char):
            result.append({"token": char, "category": "cjk_text"})
        elif char.isalpha() and unicodedata.name(char, "").startswith("LATIN "):
            result.append({"token": char, "category": "latin_text"})
    return result


class CerEvaluator:
    """Score mixed-script text after unit alignment.

    The evaluator excludes structural labels and math spans through the shared
    character-record helpers, and returns the established JSON-ready metrics.
    """

    @staticmethod
    def strip_label(text, label):
        """Remove ``label`` only when it appears at the beginning of ``text``."""
        text, label = str(text or ""), str(label or "")
        return text[len(label):] if label and text.startswith(label) else text

    @staticmethod
    def text_records(text):
        """Return CER character records, omitting text inside math delimiters."""
        return _text_script_records(text)

    def mixed_script_cer(self, rows):
        """Return the legacy summary containing overall CER and per-script CER."""
        classes = {"cjk_text": Counter(), "latin_text": Counter()}
        aligned_units = 0
        excluded = {"display_equation", "figure", "table", "table_cell"}
        for row in rows:
            if row.get("operation") != "match" or not row.get("count_in_metrics", True):
                continue
            if row.get("unit_type") in excluded:
                continue
            reference_text = self.strip_label(row.get("gold_text"), row.get("gold_label"))
            ocr_text = self.strip_label(row.get("ocr_text"), row.get("ocr_label"))
            reference = self.text_records(reference_text)
            hypothesis = self.text_records(ocr_text)
            edits, _, _ = edit_alignment(reference, hypothesis)
            for record in reference:
                classes[record["category"]]["reference_characters"] += 1
            for edit in edits:
                category = edit.get("category") or "latin_text"
                classes[category][edit["operation"] + "s"] += 1
            aligned_units += 1

        active = [counts for counts in classes.values() if counts["reference_characters"]]
        overall = self._bucket()
        for counts in active:
            overall["reference_characters"] += counts["reference_characters"]
            for key in ("substitutions", "insertions", "deletions"):
                overall[key] += counts[key]

        def legacy_result(counts):
            errors = sum(counts[key] for key in ("substitutions", "insertions", "deletions"))
            denominator = counts["reference_characters"]
            return {
                **dict(counts),
                "total_errors": errors,
                "cer": round(errors / denominator, 6) if denominator else None,
            }

        return {
            "scope": "aligned unit text; CJK and Latin letters outside math; labels and structural units excluded",
            "aligned_units": aligned_units,
            "overall": legacy_result(overall),
            "by_script": {
                name: legacy_result(counts) for name, counts in classes.items()
            },
        }

    @classmethod
    def _records(cls, unit):
        """Make CER records for eligible prose, excluding labels and math."""
        if unit is None or unit.get("unit_type") in {
            "display_equation", "figure", "table", "table_cell",
        }:
            return []
        text = cls.strip_label(unit.get("text", ""), unit.get("label"))
        return _text_script_records(text)

    @staticmethod
    def _bucket():
        """Create an empty CER count bucket."""
        return {
            "substitutions": 0,
            "insertions": 0,
            "deletions": 0,
            "reference_characters": 0,
        }

    @staticmethod
    def _result(counts):
        """Add total errors and CER to a count bucket."""
        errors = sum(counts[key] for key in ("substitutions", "insertions", "deletions"))
        denominator = counts["reference_characters"]
        rate = errors / denominator if denominator else None
        return {
            **counts,
            "total_errors": errors,
            "cer": round(rate, 6) if rate is not None else None,
            "error_percent": round(rate * 100, 3) if rate is not None else None,
        }

    def evaluate(self, rows, ocr_units=None, reference_units=None):
        """Return overall, per-script, and per-unit CER summaries."""
        totals = defaultdict(self._bucket)
        per_unit, alignable = [], 0
        for row in rows:
            if row.get("operation") != "match" or not row.get("count_in_metrics", True):
                continue
            ocr = ocr_units.get(row.get("ocr_unit_id")) if ocr_units is not None else None
            reference = reference_units.get(row.get("gold_unit_id")) if reference_units is not None else None
            if ocr_units is not None and ocr is None or reference_units is not None and reference is None:
                continue
            if ocr_units is None:
                ocr = {"unit_type": row.get("unit_type"), "text": row.get("ocr_text", ""), "label": row.get("ocr_label")}
            if reference_units is None:
                reference = {"unit_type": row.get("unit_type"), "text": row.get("gold_text", ""), "label": row.get("gold_label")}
            reference_records = self._records(reference)
            ocr_records = self._records(ocr)
            edits, distance, reference_length = edit_alignment(reference_records, ocr_records)
            reference_by_script = Counter(item["category"] for item in reference_records)
            active_scripts = {name for name, count in reference_by_script.items() if count}
            scored = [edit for edit in edits if (edit.get("category") or "latin_text") in active_scripts]
            scored_counts = Counter(edit["operation"] for edit in scored)
            for item in reference_records:
                totals[item.get("category") or "other_text"]["reference_characters"] += 1
            for edit in edits:
                category = edit.get("category") or "other_text"
                operation = edit["operation"] + "s"
                totals[category][operation] += 1
            per_unit.append({
                "unit_type": row.get("unit_type"),
                "ocr_unit_id": row.get("ocr_unit_id"),
                "gold_unit_id": row.get("gold_unit_id"),
                "reference_characters": reference_length,
                "substitutions": scored_counts["substitution"],
                "insertions": scored_counts["insertion"],
                "deletions": scored_counts["deletion"],
                "total_errors": sum(scored_counts.values()),
                "cer": round(sum(scored_counts.values()) / reference_length, 6) if reference_length else None,
            })
            alignable += 1

        overall = self._bucket()
        for category_counts in totals.values():
            if not category_counts["reference_characters"]:
                continue
            overall["reference_characters"] += category_counts["reference_characters"]
            for key in ("substitutions", "insertions", "deletions"):
                overall[key] += category_counts[key]
        return {
            "alignable_unit_count": alignable,
            "scope": "aligned prose units; CJK and Latin characters outside dollar-delimited math; only script classes with reference characters contribute to aggregate CER; structural labels, figures, tables, and equation units excluded",
            "overall": self._result(overall),
            "by_content_class": {
                category: self._result(counts)
                for category, counts in sorted(totals.items())
            },
            "by_unit": per_unit,
        }

    def exact_match_rate(self, rows):
        """Return the exact mixed-script match count and rate."""
        exact = matched = 0
        for row in rows:
            if row.get("operation") != "match" or not row.get("count_in_metrics", True):
                continue
            if row.get("unit_type") in {"display_equation", "figure", "table", "table_cell"}:
                continue
            gold_text = self.strip_label(row.get("gold_text"), row.get("gold_label"))
            ocr_text = self.strip_label(row.get("ocr_text"), row.get("ocr_label"))
            _, distance, _ = edit_alignment(
                _text_script_records(gold_text), _text_script_records(ocr_text)
            )
            matched += 1
            exact += distance == 0
        return {
            "exact_match": {
                "exact_units": exact,
                "matched_units": matched,
                "rate": round(exact / matched, 6) if matched else None,
            }
        }

    def confusion_table(self, rows, ocr_units, reference_units, limit=50):
        """Return the most common gold-to-OCR character substitutions."""
        confusion = Counter()
        for row in rows:
            if row.get("operation") != "match" or not row.get("count_in_metrics", True):
                continue
            ocr = ocr_units.get(row.get("ocr_unit_id"))
            reference = reference_units.get(row.get("gold_unit_id"))
            if ocr is None or reference is None:
                continue
            edits, _, _ = edit_alignment(self._records(reference), self._records(ocr))
            for edit in edits:
                if edit["operation"] == "substitution":
                    confusion[(edit.get("gold") or "", edit.get("ocr") or "", edit.get("category") or "other_text")] += 1
        return [
            {"gold": gold, "ocr": ocr, "category": category, "count": count}
            for (gold, ocr, category), count in confusion.most_common(limit)
        ]


def build_cjk_evaluation_input(ocr_document_path, reference_document_path,
                              alignment_path, output_path):
    """Build the rows and unit maps consumed by CJK evaluation."""
    ocr_document = json.loads(Path(ocr_document_path).read_text(encoding="utf-8"))
    reference_document = json.loads(Path(reference_document_path).read_text(encoding="utf-8"))
    payload = {
        "rows": json.loads(Path(alignment_path).read_text(encoding="utf-8")),
        "ocr_units": unit_lookup(ocr_document),
        "reference_units": unit_lookup(reference_document),
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def main(input_path: Path, output_path: Path) -> Path:
    """Evaluate CER from an alignment JSON file and write the report."""
    source, destination = Path(input_path), Path(output_path)
    data = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(data, list):
        rows, ocr_units, reference_units = data, None, None
    else:
        rows = data["rows"]
        ocr_units = data.get("ocr_units")
        reference_units = data.get("reference_units")
    report = CerEvaluator().evaluate(rows, ocr_units, reference_units)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination
