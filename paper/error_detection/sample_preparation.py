"""Prepare separated, reviewable OCR text and structural candidate datasets."""

from __future__ import annotations

import json
import re
from pathlib import Path


TEXT_UNIT_TYPES = {"question", "sub_question", "statement", "text"}
FRAGMENT_UNIT_TYPES = {"choice"}
TABLE_UNIT_TYPES = {"table", "table_cell"}
EQUATION_UNIT_TYPES = {"inline_equation", "display_equation"}
SENTENCE_BOUNDARY = re.compile(r"(?<=[。！？；!?])|(?<=\.)\s+(?=[^\d\s])")


class TrainingSamplePreparer:
    """Export paired sentence candidates plus separate review-only datasets."""

    def prepare(self, unit_report, structure_report, output_path, *, document_id="exam"):
        text_data = self._read(unit_report)
        structure_data = self._read(structure_report)
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        text_samples = []
        questionable = []
        table_samples = []
        fragment_samples = []
        seen_text_pairs = set()
        seen_aux_pairs = set()

        for row in text_data.get("unit_alignments", []):
            unit_type = row.get("unit_type")
            if unit_type in EQUATION_UNIT_TYPES:
                continue

            ocr_text = self._keep_text(row.get("ocr_text")) if row.get("ocr_unit_id") else None
            gold_text = self._keep_text(row.get("gold_text")) if row.get("gold_unit_id") else None
            if unit_type in TABLE_UNIT_TYPES:
                self._append_auxiliary(
                    table_samples, seen_aux_pairs, document_id, row, unit_type,
                    ocr_text, gold_text, "table_candidate",
                )
                continue
            if unit_type in FRAGMENT_UNIT_TYPES:
                self._append_auxiliary(
                    fragment_samples, seen_aux_pairs, document_id, row, unit_type,
                    ocr_text, gold_text, "fragment_candidate",
                )
                continue
            if unit_type not in TEXT_UNIT_TYPES:
                continue

            # An empty side is an insertion/deletion or an unmatched unit, not
            # a paired correction example. Preserve it for alignment review.
            if ocr_text is None or gold_text is None:
                questionable.append(self._questionable_record(
                    document_id, row, unit_type, ocr_text, gold_text,
                    "incomplete_pair",
                ))
                continue

            if (row.get("operation") != "match" or row.get("excluded", False)
                    or row.get("similarity") is None or row.get("similarity", 0) < 0.70):
                questionable.append(self._questionable_record(
                    document_id, row, unit_type, ocr_text, gold_text,
                    "uncertain_alignment",
                ))
                continue

            ocr_sentences = self._sentences(ocr_text)
            gold_sentences = self._sentences(gold_text)
            if len(ocr_sentences) != len(gold_sentences):
                questionable.append(self._questionable_record(
                    document_id, row, unit_type, ocr_text, gold_text,
                    "sentence_boundary_mismatch",
                ))
                continue

            for sentence_index, (ocr_sentence, gold_sentence) in enumerate(
                zip(ocr_sentences, gold_sentences), start=1
            ):
                if not ocr_sentence.strip() or not gold_sentence.strip():
                    continue
                identity = (row.get("ocr_unit_id"), row.get("gold_unit_id"), ocr_sentence, gold_sentence)
                if identity in seen_text_pairs:
                    continue
                seen_text_pairs.add(identity)
                is_clean = ocr_sentence == gold_sentence
                text_samples.append({
                    "sample_id": f"{document_id}:text:{len(text_samples) + 1:06d}",
                    "document_id": document_id,
                    "input": ocr_sentence,
                    "target": gold_sentence,
                    "labels": [],
                    "review_status": "pending",
                    "candidate_kind": "clean_candidate" if is_clean else "edit_candidate",
                    "provenance": {
                        **self._provenance(row, unit_type),
                        "sentence_index": sentence_index,
                    },
                    "annotation": {
                        "is_error": None,
                        "error_type": None,
                        "corrected_ocr": None,
                    },
                })

        structure_samples = self._structure_samples(structure_data, document_id)
        self._write_jsonl(destination, text_samples)
        self._write_jsonl(destination.with_name("table_candidates.jsonl"), table_samples)
        self._write_jsonl(destination.with_name("fragment_candidates.jsonl"), fragment_samples)
        self._write_jsonl(destination.with_name("structure_candidates.jsonl"), structure_samples)
        self._write_jsonl(destination.with_name("questionable_alignments.jsonl"), questionable)
        return destination

    @classmethod
    def _append_auxiliary(cls, samples, seen, document_id, row, unit_type,
                          ocr_text, gold_text, sample_kind):
        identity = (row.get("ocr_unit_id"), row.get("gold_unit_id"), unit_type)
        if identity in seen or (ocr_text is None and gold_text is None):
            return
        seen.add(identity)
        samples.append({
            "sample_id": f"{document_id}:{sample_kind}:{len(samples) + 1:06d}",
            "document_id": document_id,
            "input": ocr_text or "",
            "target": gold_text or "",
            "labels": [],
            "review_status": "pending",
            "candidate_kind": sample_kind,
            "provenance": cls._provenance(row, unit_type),
        })

    @staticmethod
    def _questionable_record(document_id, row, unit_type, ocr_text, gold_text, reason):
        return {
            "sample_id": f"{document_id}:alignment_review:{row.get('ocr_unit_id') or 'none'}:{row.get('gold_unit_id') or 'none'}",
            "document_id": document_id,
            "input": ocr_text or "",
            "target": gold_text or "",
            "review_status": "pending",
            "review_reason": reason,
            "provenance": TrainingSamplePreparer._provenance(row, unit_type),
        }

    @staticmethod
    def _structure_samples(structure_data, document_id):
        samples = []
        for question in structure_data.get("questions", []):
            for finding_index, finding in enumerate(question.get("errors", []), start=1):
                samples.append({
                    "sample_id": f"{document_id}:structure:{len(samples) + 1:06d}",
                    "document_id": document_id,
                    "ocr_question": question.get("ocr_question_number"),
                    "reference_question": question.get("reference_question_number"),
                    "finding": finding,
                    "review_status": "pending",
                    "label": None,
                    "provenance": {
                        "ocr_unit_id": question.get("ocr_unit_id"),
                        "gold_unit_id": question.get("gold_unit_id"),
                        "finding_index": finding_index,
                    },
                })
        return samples

    @staticmethod
    def _provenance(row, unit_type):
        return {
            "unit_type": unit_type,
            "ocr_unit_id": row.get("ocr_unit_id"),
            "gold_unit_id": row.get("gold_unit_id"),
            "ocr_parent_id": row.get("ocr_parent_id"),
            "gold_parent_id": row.get("gold_parent_id"),
            "ocr_location": row.get("ocr_location"),
            "gold_location": row.get("gold_location"),
            "operation": row.get("operation"),
            "similarity": row.get("similarity"),
            "match_method": row.get("match_method"),
            "excluded": row.get("excluded", False),
        }

    @staticmethod
    def _sentences(text):
        return [part for part in SENTENCE_BOUNDARY.split(text) if part.strip()]

    @staticmethod
    def _keep_text(value):
        if value is None:
            return None
        value = str(value)
        return value if value.strip() else None

    @staticmethod
    def _write_jsonl(path, samples):
        path.write_text(
            "".join(json.dumps(sample, ensure_ascii=False) + "\n" for sample in samples),
            encoding="utf-8",
        )

    @staticmethod
    def _read(source):
        if isinstance(source, dict):
            return source
        return json.loads(Path(source).read_text(encoding="utf-8"))
