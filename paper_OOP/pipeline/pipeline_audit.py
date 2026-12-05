"""Balanced alignment-review sampling with preservation of human annotations."""

from __future__ import annotations

import json
import random

from paper_OOP.unit_extraction import document_units


class AuditSampler:
    """Select review rows by unit type and carry prior labels across runs."""

    REVIEW_FIELDS = (
        "alignment_review_label",
        "conversion_noise",
        "human_review_label",
        "review_notes",
    )

    def sample(self, rows, raw_ocr, raw_reference, *, size=30, seed=31, previous_path=None):
        """Return a balanced sample plus stale rows that still have human labels."""
        previous = self._read_previous(previous_path)
        grouped = {}
        for row in rows:
            grouped.setdefault(row["unit_type"], []).append(row)

        rng = random.Random(seed)
        selected = []
        target_size = min(size, len(rows))
        while len(selected) < target_size:
            progressed = False
            for kind in sorted(grouped):
                if grouped[kind] and len(selected) < target_size:
                    selected.append(grouped[kind].pop(rng.randrange(len(grouped[kind]))))
                    progressed = True
            if not progressed:
                break

        raw_ocr_units = self._unit_lookup(raw_ocr)
        raw_reference_units = self._unit_lookup(raw_reference)
        result, selected_keys = [], set()
        for row in selected:
            item = self._audit_record(row, raw_ocr_units, raw_reference_units)
            key = self._row_key(item)
            selected_keys.add(key)
            old = previous.get(key, {})
            for field in self.REVIEW_FIELDS:
                if old.get(field) is not None:
                    item[field] = old[field]
            result.append(item)

        for key, old in previous.items():
            has_review = any(old.get(field) is not None for field in self.REVIEW_FIELDS)
            if has_review and key not in selected_keys:
                stale = dict(old)
                stale["alignment_review_stale"] = True
                result.append(stale)
        return result

    def _read_previous(self, path):
        """Read a prior JSONL sample while skipping malformed lines safely."""
        previous = {}
        if path is None or not path.is_file():
            return previous
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            previous[self._row_key(item)] = item
        return previous

    @staticmethod
    def _unit_lookup(document):
        """Index extracted question, subquestion, equation, and content units."""
        _, groups = document_units(document)
        return {
            unit["unit_id"]: unit
            for group in groups.values()
            for unit in [
                group["question"],
                *group["sub_questions"],
                *group["display_equations"],
                *group["content_units"],
            ]
        }

    @staticmethod
    def _audit_record(row, raw_ocr_units, raw_reference_units):
        """Create one editable record with raw and normalized evidence."""
        raw_ocr = raw_ocr_units.get(row.get("ocr_unit_id")) or {}
        raw_reference = raw_reference_units.get(row.get("gold_unit_id")) or {}
        return {
            "unit_type": row["unit_type"],
            "ocr_unit_id": row.get("ocr_unit_id"),
            "gold_unit_id": row.get("gold_unit_id"),
            "match_method": row.get("match_method"),
            "comparison_method": row.get("comparison_method"),
            "used_parent_fallback": row.get("used_parent_fallback", False),
            "operation": row.get("operation"),
            "count_in_metrics": row.get("count_in_metrics", True),
            "ocr_raw": raw_ocr.get("text"),
            "ocr_normalized": row.get("ocr_text"),
            "gold_raw_tex_to_md": raw_reference.get("text"),
            "gold_normalized_markdown": row.get("gold_text"),
            "token_errors": row.get("labeled_errors", []),
            "alignment_review_label": None,
            "conversion_noise": None,
            "human_review_label": None,
            "review_notes": None,
        }

    @staticmethod
    def _row_key(item):
        """Identify the same alignment between runs, independent of row order."""
        return item.get("ocr_unit_id"), item.get("gold_unit_id"), item.get("operation")
