"""Compare document structure from extracted units and their alignment."""
from __future__ import annotations
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from paper.dataclasses import (
    DocumentUnitIndex, EquationUnit, QuestionUnit, QuestionUnitGroup,
    SubQuestionUnit, TableCellUnit, TableUnit, Unit, UnitAlignment,
)


@dataclass(frozen=True)
class StructureComparisonInput:
    """Inputs to structural analysis after unit extraction and matching."""

    ocr_units: DocumentUnitIndex
    gold_units: DocumentUnitIndex
    matched_rows: list[UnitAlignment | dict[str, Any]]


def _row_dict(row):
    return row.to_dict() if isinstance(row, UnitAlignment) else row


def _unit_map(index):
    return {unit.unit_id: unit for unit in index.all_units()}


def _section_key(value):
    """Ignore an optional Chinese section ordinal when comparing headings."""
    value = re.sub(r"^\s*[一二三四五六七八九十]+\s*[、.．:：)]\s*", "", str(value or ""))
    return re.sub(r"\s+", "", value)


class StructureComparator:
    """Build structural findings using alignment decisions as the pair source."""

    def compare(self, inputs: StructureComparisonInput):
        rows = [_row_dict(row) for row in inputs.matched_rows]
        ocr_units, gold_units = _unit_map(inputs.ocr_units), _unit_map(inputs.gold_units)
        ocr_questions = {unit.unit_id: unit for unit in inputs.ocr_units.questions}
        gold_questions = {unit.unit_id: unit for unit in inputs.gold_units.questions}
        details = []
        errors = defaultdict(int)
        previous_ocr_section = None
        previous_gold_section = None

        # Question pairs are selected by the matching stage. Do not realign them here.
        for row in rows:
            if row.get("unit_type") != "question":
                continue
            op, oid, gid = row.get("operation"), row.get("ocr_unit_id"), row.get("gold_unit_id")
            ocr_q, gold_q = ocr_questions.get(oid), gold_questions.get(gid)
            question_result = {
                "ocr_unit_id": oid,
                "gold_unit_id": gid,
                "ocr_question": getattr(ocr_q, "number", None),
                "reference_question": getattr(gold_q, "number", None),
                "ocr_question_number": getattr(ocr_q, "number", None),
                "reference_question_number": getattr(gold_q, "number", None),
                "ocr_ordinal": getattr(ocr_q, "ordinal", None),
                "reference_ordinal": getattr(gold_q, "ordinal", None),
                "ocr_section": getattr(ocr_q, "section", None),
                "reference_section": getattr(gold_q, "section", None),
                "match_method": row.get("match_method", "unmatched"),
                "comparison_method": row.get("comparison_method", "unmatched"),
                "used_parent_fallback": row.get("used_parent_fallback", False),
                "errors": [],
            }
            if op in {"match", "excluded_low_similarity"} and ocr_q and gold_q and ocr_q.number != gold_q.number:
                question_result["errors"].append({
                    "type": "question_number_mismatch", "location": "question",
                    "detail": {"ocr": ocr_q.number, "reference": gold_q.number},
                })
            if (op in {"match", "excluded_low_similarity"} and ocr_q and gold_q
                    and _section_key(ocr_q.section) != _section_key(gold_q.section)):
                missing_in_ocr = (
                    previous_ocr_section is not None
                    and _section_key(ocr_q.section) == _section_key(previous_ocr_section)
                    and _section_key(gold_q.section) != _section_key(previous_gold_section)
                )
                repeated_mismatch = (
                    previous_ocr_section is not None
                    and _section_key(ocr_q.section) == _section_key(previous_ocr_section)
                    and _section_key(gold_q.section) == _section_key(previous_gold_section)
                )
                if not repeated_mismatch:
                    question_result["errors"].append({
                        "type": "section_heading_missing_in_ocr" if missing_in_ocr else "section_heading_mismatch",
                        "location": "section_heading",
                        "detail": {"ocr": ocr_q.section, "reference": gold_q.section},
                    })
            elif op in {"ocr_only", "gold_only"}:
                finding_type = "extra_question_in_ocr" if op == "ocr_only" else "question_missing_in_ocr"
                question_result["errors"].append({"type": finding_type, "location": "question",
                                                   "detail": {"number": getattr(ocr_q if op == "ocr_only" else gold_q, "number", None)}})
            for error in question_result["errors"]:
                errors[error["type"]] += 1
            details.append(question_result)
            if ocr_q and gold_q:
                previous_ocr_section, previous_gold_section = ocr_q.section, gold_q.section

        # Alignment rows provide exact pair and order decisions. Indexes retain
        # dimensions, parent links, and any units omitted from the match output.
        by_question_ids = {}
        for row, detail in zip((r for r in rows if r.get("unit_type") == "question"), details):
            for index, question_id in ((inputs.ocr_units, row.get("ocr_unit_id")),
                                       (inputs.gold_units, row.get("gold_unit_id"))):
                group = index.groups.get(question_id)
                if group:
                    for unit in [group.question, *group.sub_questions, *group.equations, *group.content_units]:
                        by_question_ids[unit.unit_id] = detail
        positions = defaultdict(list)
        for row in rows:
            op, kind = row.get("operation"), row.get("unit_type")
            if kind == "question" or kind in {"inline_equation", "display_equation"}:
                continue
            if op in {"ocr_only", "gold_only"}:
                side = "ocr" if op == "ocr_only" else "gold"
                unit = (ocr_units if side == "ocr" else gold_units).get(row.get("ocr_unit_id") if side == "ocr" else row.get("gold_unit_id"))
                if kind in {"inline_equation", "display_equation"}:
                    # Equation presence and content are evaluated by the math
                    # report, which retains equation IDs and source locations.
                    continue
                finding_type = {
                    ("ocr", "table"): "unexpected_table", ("gold", "table"): "table_missing_in_ocr",
                    ("ocr", "figure"): "unexpected_figure", ("gold", "figure"): "figure_missing_in_ocr",
                }.get((side, kind), "extra_block_in_ocr" if side == "ocr" else "block_missing_in_ocr")
                finding = {"type": finding_type, "location": getattr(unit, "location", "") or "",
                           "detail": {"kind": kind, "unit_id": getattr(unit, "unit_id", None),
                                      "parent_unit_id": getattr(unit, "parent_unit_id", None)}}
                errors[finding_type] += 1
                parent_id = getattr(unit, "parent_unit_id", None)
                target = by_question_ids.get(parent_id)
                if target:
                    target["errors"].append(finding)
                continue
            if op in {"match", "excluded_low_similarity"}:
                ocr_unit, gold_unit = ocr_units.get(row.get("ocr_unit_id")), gold_units.get(row.get("gold_unit_id"))
                if ocr_unit and gold_unit:
                    if ocr_unit.unit_type != gold_unit.unit_type:
                        mismatch_type = {
                            "table": "table_not_rendered", "figure": "figure_missing_or_misrendered",
                        }.get(gold_unit.unit_type, "unexpected_table" if ocr_unit.unit_type == "table" else "unexpected_figure" if ocr_unit.unit_type == "figure" else "block_type_or_order_mismatch")
                        finding = {"type": mismatch_type, "location": gold_unit.location or ocr_unit.location or "",
                                   "detail": {"ocr_kind": ocr_unit.unit_type, "reference_kind": gold_unit.unit_type}}
                        target = by_question_ids.get(ocr_unit.parent_unit_id)
                        if target:
                            target["errors"].append(finding)
                        errors[mismatch_type] += 1
                    if getattr(ocr_unit, "label", "") != getattr(gold_unit, "label", "") and (getattr(ocr_unit, "label", "") or getattr(gold_unit, "label", "")):
                        parent_id = ocr_unit.parent_unit_id
                        target = by_question_ids.get(parent_id)
                        finding = {"type": "block_number_or_label_mismatch", "location": gold_unit.location or "",
                                   "detail": {"kind": kind, "ocr": ocr_unit.label, "reference": gold_unit.label}}
                        if target:
                            target["errors"].append(finding)
                        errors[finding["type"]] += 1
                    oi, gi = _block_index(ocr_unit.location), _block_index(gold_unit.location)
                    parent_id = ocr_unit.parent_unit_id
                    if oi is not None and gi is not None:
                        positions[parent_id].append((oi, gi))

        # Report missing and extra units, including descendants absent from rows.
        represented_ocr = {row.get("ocr_unit_id") for row in rows if row.get("ocr_unit_id")}
        represented_gold = {row.get("gold_unit_id") for row in rows if row.get("gold_unit_id")}
        for side, index, represented in (("ocr", inputs.ocr_units, represented_ocr), ("gold", inputs.gold_units, represented_gold)):
            for unit in index.all_units():
                if unit.unit_type == "question" or unit.unit_id in represented:
                    continue
                op = "ocr_only" if side == "ocr" else "gold_only"
                finding_type = "extra_block_in_ocr" if side == "ocr" else "block_missing_in_ocr"
                finding = {"type": finding_type, "location": unit.location or "",
                           "detail": {"kind": unit.unit_type, "unit_id": unit.unit_id,
                                      "parent_unit_id": unit.parent_unit_id, "source_question": _source_owner(index, unit)}}
                errors[finding_type] += 1
                parent_id = unit.parent_unit_id
                target = by_question_ids.get(parent_id)
                if target:
                    target["errors"].append(finding)

        for parent_id, pairs in positions.items():
            ordered = sorted(pairs)
            if any(ordered[i][1] > ordered[i + 1][1] for i in range(len(ordered) - 1)):
                finding = {"type": "block_order_mismatch", "location": "question",
                           "detail": {"matched_block_positions": ordered}}
                target = by_question_ids.get(parent_id)
                if target:
                    target["errors"].append(finding)
                errors[finding["type"]] += 1

        # Table dimensions live on extraction records and can expose a render failure
        # even when a table row is matched by the alignment stage.
        for row in rows:
            if row.get("unit_type") != "table" or row.get("operation") != "match":
                continue
            ocr_table = ocr_units.get(row.get("ocr_unit_id"))
            gold_table = gold_units.get(row.get("gold_unit_id"))
            if ocr_table and gold_table and getattr(ocr_table, "row_widths", []) != getattr(gold_table, "row_widths", []):
                errors["table_dimension_mismatch"] += 1

        return {
            "question_pair_count": sum(row.get("unit_type") == "question" and row.get("operation") in {"match", "excluded_low_similarity"} for row in rows),
            "unit_counts": {
                "ocr": _unit_counts(inputs.ocr_units),
                "reference": _unit_counts(inputs.gold_units),
            },
            "error_counts": dict(sorted(errors.items())),
            "questions": details,
        }


def compare_structure(inputs: StructureComparisonInput):
    return StructureComparator().compare(inputs)


def _block_index(location):
    if not location or not location.startswith("block["):
        return None
    try:
        return int(location[6:location.index("]")])
    except (ValueError, IndexError):
        return None


def _source_owner(index, unit):
    for key, group in index.groups.items():
        if unit.unit_id == key or unit.parent_unit_id == key:
            return group.source_question
    return None


def _unit_counts(index):
    counts = defaultdict(int)
    for unit in index.all_units():
        counts[unit.unit_type] += 1
    return dict(sorted(counts.items()))


def write_reports(ocr_units: DocumentUnitIndex, gold_units: DocumentUnitIndex,
                  matched_rows: list[UnitAlignment | dict[str, Any]],
                  alignment_path: Path, structure_path: Path):
    """Write alignment rows and structural findings from already extracted inputs."""
    alignment_path, structure_path = Path(alignment_path), Path(structure_path)
    rows = [_row_dict(row) for row in matched_rows]
    report = compare_structure(StructureComparisonInput(ocr_units, gold_units, rows))
    for path, payload in ((alignment_path, rows), (structure_path, report)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rows, report


def _read_index(path):
    """Load the JSON form written by ``DocumentUnitIndex.to_dict``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    def unit(record):
        values = dict(record)
        unit_type = values.pop("unit_type")
        values.pop("metadata", None)
        if unit_type == "question":
            cls, known = QuestionUnit, {"number", "ordinal", "section"}
        elif unit_type == "sub_question":
            cls, known = SubQuestionUnit, {"block_index"}
        elif unit_type in {"display_equation", "inline_equation"}:
            cls, known = EquationUnit, {"expression", "delimiter", "parent_subquestion_id", "char_start", "char_end"}
        elif unit_type == "table":
            cls, known = TableUnit, {"row_widths"}
        elif unit_type == "table_cell":
            cls, known = TableCellUnit, {"cell_index"}
        else:
            cls, known = Unit, set()

        base_keys = {"unit_id", "text", "parent_unit_id", "location", "label"}
        base = {key: values.pop(key) for key in list(base_keys) if key in values}
        extras = {key: values.pop(key) for key in list(known) if key in values}
        metadata = values
        return cls(**base, unit_type=unit_type, metadata=metadata, **extras)

    questions = [unit(item) for item in data.get("questions", [])]
    groups = {}
    for key, raw in data.get("groups", {}).items():
        groups[key] = QuestionUnitGroup(
            question=unit(raw["question"]),
            sub_questions=[unit(item) for item in raw.get("sub_questions", [])],
            equations=[unit(item) for item in raw.get("equations", raw.get("display_equations", []))],
            content_units=[unit(item) for item in raw.get("content_units", [])],
            source_question=raw.get("source_question", {}),
        )
    return DocumentUnitIndex(questions, groups)


def main(ocr_index_path: Path, gold_index_path: Path, alignment_path: Path,
         output_path: Path) -> Path:
    """Compare extracted indexes using saved unit matches and write findings."""
    rows = json.loads(Path(alignment_path).read_text(encoding="utf-8"))
    report = compare_structure(StructureComparisonInput(
        _read_index(ocr_index_path), _read_index(gold_index_path), rows,
    ))
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination
