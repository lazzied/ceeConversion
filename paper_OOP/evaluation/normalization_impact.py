"""Metrics describing whether normalization improved or damaged OCR text."""

from collections import Counter, defaultdict
from difflib import SequenceMatcher

from paper_OOP.unit_extraction import document_units
from .cer_evaluation import CerEvaluator
from .edit_distance import edit_alignment


class NormalizationImpact:
    """Compare aligned raw and normalized document variants."""

    def evaluate(self, raw_variant, normalized_variant):
        """Compare two variants and report unit outcomes plus character harm."""
        raw_ocr_units = self._unit_lookup(raw_variant.ocr_document)
        raw_reference_units = self._unit_lookup(self._reference_document(raw_variant))
        outcomes = defaultdict(Counter)
        per_unit = []
        ignored = {"display_equation", "figure", "table", "table_cell"}

        for row in normalized_variant.rows:
            if not row.get("count_in_metrics", True) or row.get("unit_type") in ignored:
                continue
            ocr_id, reference_id = row.get("ocr_unit_id"), row.get("gold_unit_id")
            raw_ocr = raw_ocr_units.get(ocr_id) if ocr_id else None
            raw_reference = raw_reference_units.get(reference_id) if reference_id else None
            normalized_ocr = self._row_unit(row, "ocr", ocr_id)
            normalized_reference = self._row_unit(row, "gold", reference_id)

            if row.get("operation") != "match" or raw_ocr is None or raw_reference is None:
                status = "excluded"
                raw_distance = normalized_distance = raw_rate = normalized_rate = None
            else:
                raw_distance, raw_length = self._distance(raw_ocr, raw_reference)
                normalized_distance, normalized_length = self._distance(
                    normalized_ocr, normalized_reference
                )
                raw_rate = raw_distance / raw_length if raw_length else (0.0 if not raw_distance else None)
                normalized_rate = (
                    normalized_distance / normalized_length
                    if normalized_length else (0.0 if not normalized_distance else None)
                )
                if normalized_distance == 0:
                    status = "perfect"
                elif normalized_distance < raw_distance:
                    status = "better"
                elif normalized_distance > raw_distance:
                    status = "worse"
                else:
                    status = "same"

            outcomes[row["unit_type"]][status] += 1
            per_unit.append({
                "unit_type": row["unit_type"],
                "ocr_unit_id": ocr_id,
                "gold_unit_id": reference_id,
                "status": status,
                "raw_edit_distance": raw_distance,
                "normalized_edit_distance": normalized_distance,
                "raw_cer": round(raw_rate, 6) if raw_rate is not None else None,
                "normalized_cer": round(normalized_rate, 6) if normalized_rate is not None else None,
            })

        status_names = ("better", "worse", "same", "perfect", "excluded")
        return {
            "outcomes": {
                "overall": {
                    status: sum(group[status] for group in outcomes.values())
                    for status in status_names
                },
                "by_unit_type": {
                    kind: {status: values[status] for status in status_names}
                    for kind, values in sorted(outcomes.items())
                },
                "units": per_unit,
            },
            "character_harm": self.character_harm(
                raw_variant.ocr_markdown,
                self._reference_markdown(raw_variant),
                normalized_variant.ocr_markdown,
                self._reference_markdown(normalized_variant),
            ),
        }

    @staticmethod
    def _reference_document(variant):
        """Read the reference document from either supported variant naming style."""
        document = getattr(variant, "reference_document", None)
        return getattr(variant, "gold_document", {}) if document is None else document

    @staticmethod
    def _reference_markdown(variant):
        """Read reference Markdown from either supported variant naming style."""
        markdown = getattr(variant, "reference_markdown", None)
        return getattr(variant, "gold_markdown", "") if markdown is None else markdown

    @staticmethod
    def _row_unit(row, side, unit_id):
        """Build a text unit from one side of an aligned row."""
        if not unit_id:
            return None
        return {
            "unit_type": row["unit_type"],
            "text": row.get(f"{side}_text") or "",
        }

    @staticmethod
    def _unit_lookup(document):
        """Index question, subquestion, equation, and content units by ID."""
        _, tree = document_units(document)
        return {
            unit["unit_id"]: unit
            for group in tree.values()
            for unit in [
                group["question"],
                *group["sub_questions"],
                *group["display_equations"],
                *group["content_units"],
            ]
        }

    @staticmethod
    def _distance(ocr_unit, reference_unit):
        """Return edit distance and reference character count for one unit pair."""
        _, distance, length = edit_alignment(
            CerEvaluator._records(reference_unit), CerEvaluator._records(ocr_unit)
        )
        return distance, length

    def character_harm(self, raw_ocr, raw_reference, normalized_ocr, normalized_reference):
        """Measure the share of raw-correct characters made incorrect by normalization."""
        raw_ocr = [char for char in raw_ocr if not char.isspace()]
        raw_reference = [char for char in raw_reference if not char.isspace()]
        normalized_ocr = [char for char in normalized_ocr if not char.isspace()]
        normalized_reference = [char for char in normalized_reference if not char.isspace()]
        correct_pairs = []
        for block in SequenceMatcher(a=raw_reference, b=raw_ocr, autojunk=False).get_matching_blocks():
            correct_pairs.extend((block.b + offset, block.a + offset) for offset in range(block.size))
        ocr_map = self._equal_index_map(raw_ocr, normalized_ocr)
        reference_map = self._equal_index_map(raw_reference, normalized_reference)
        damaged = sum(
            1 for ocr_index, ref_index in correct_pairs
            if ocr_map.get(ocr_index) is None
            or reference_map.get(ref_index) is None
            or normalized_ocr[ocr_map[ocr_index]] != normalized_reference[reference_map[ref_index]]
        )
        return {
            "raw_correct_character_count": len(correct_pairs),
            "correct_characters_wrongly_changed": damaged,
            "share_wrongly_changed": round(damaged / len(correct_pairs), 6) if correct_pairs else None,
            "definition": "A raw OCR/gold character match is counted as damaged if normalization does not preserve a matching normalized OCR/gold character.",
        }

    @staticmethod
    def _equal_index_map(before, after):
        """Map unchanged character indexes from one string into another."""
        mapping = {}
        for block in SequenceMatcher(a=before, b=after, autojunk=False).get_matching_blocks():
            for offset in range(block.size):
                mapping[block.a + offset] = block.b + offset
        return mapping
