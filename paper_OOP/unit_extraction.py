"""Typed extraction of alignment units from parsed exam documents."""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import asdict, is_dataclass
from typing import Any

from paper_OOP.constants import DISPLAY_MATH, INLINE_MATH, STANDALONE_MATH, TABLE_CELL, TABLE_ROW
from paper_OOP.dataclasses import (
    DocumentUnitIndex, EquationUnit, QuestionUnit, QuestionUnitGroup,
    SubQuestionUnit, TableCellUnit, TableUnit, Unit,
)


def _mapping(value: Any) -> dict[str, Any]:
    """Accept parser dataclasses as well as their JSON-compatible mappings."""
    if isinstance(value, dict):
        return value
    return asdict(value) if is_dataclass(value) else {}


class QuestionExtractor:
    """Flatten sections and create stable question-level alignment records."""

    def extract(self, document: Any) -> list[dict[str, Any]]:
        doc = _mapping(document)
        result = []
        for section_index, raw_section in enumerate(doc.get("sections", [])):
            section = _mapping(raw_section)
            for question_index, raw_question in enumerate(section.get("questions", [])):
                question = _mapping(raw_question)
                result.append({
                    **question,
                    "_section_index": section_index,
                    "_section_title": section.get("title", ""),
                    "_ordinal": len(result) + 1,
                    "_unit_id": f"s{section_index + 1}.q{question_index + 1}",
                })
        return result

    def to_unit(self, question: dict[str, Any]) -> QuestionUnit:
        return QuestionUnit(
            unit_id=question["_unit_id"], unit_type="question",
            text=str(question.get("stem", "")), number=question.get("number"),
            ordinal=question.get("_ordinal", 0), section=question.get("_section_title", ""),
        )


class SubQuestionExtractor:
    """Extract labeled sub-questions and disambiguate repeated labels."""

    def extract(self, question: dict[str, Any]) -> list[SubQuestionUnit]:
        occurrences: dict[str, int] = {}
        units = []
        for block_index, raw_block in enumerate(question.get("blocks", [])):
            block = _mapping(raw_block)
            if block.get("kind") != "sub_question":
                continue
            label = str(block.get("label", ""))
            occurrences[label] = occurrences.get(label, 0) + 1
            units.append(SubQuestionUnit(
                unit_id=f"{question['_unit_id']}.sub{label}.{occurrences[label]}",
                unit_type="sub_question", text=str(block.get("text", "")),
                parent_unit_id=question["_unit_id"], location=f"block[{block_index}]",
                label=label, block_index=block_index,
            ))
        return units


class EquationExtractor:
    """Extract inline/display expressions and retain source offsets and ownership."""

    def extract_inline(self, text: str) -> list[tuple[int, int, str, str]]:
        return [(m.start(), m.end(), m.group(1), "$") for m in INLINE_MATH.finditer(text)]

    def extract_display(self, text: str) -> list[tuple[int, int, str, str]]:
        records = []
        for match in DISPLAY_MATH.finditer(text):
            expression = match.group(1) if match.group(1) is not None else match.group(2)
            delimiter = "$$" if match.group(1) is not None else r"\["
            records.append((match.start(), match.end(), expression, delimiter))
        return records

    def extract(self, question: dict[str, Any], subquestions: list[SubQuestionUnit]) -> list[EquationUnit]:
        sub_by_label = {unit.label: unit.unit_id for unit in subquestions}
        sources = [("stem", str(question.get("stem", "")), None)]
        for block_index, raw_block in enumerate(question.get("blocks", [])):
            block = _mapping(raw_block)
            text = str(block.get("text", ""))
            if not text:
                continue
            label = str(block.get("follows_sub_question") or "")
            sources.append((f"block[{block_index}]", text, sub_by_label.get(label)))
        equations = []
        for location, text, parent_id in sources:
            spans = self.extract_display(text)
            # Standalone single-dollar math is a display equation in legacy data;
            # do not duplicate it as an inline expression.
            standalone = STANDALONE_MATH.match(text.strip())
            if not spans and standalone:
                start = text.find("$")
                spans = [(start, start + len(text.strip()), standalone.group(1), "$")]
            else:
                spans += self.extract_inline(text)
            spans.sort(key=lambda record: record[0])
            for start, end, expression, delimiter in spans:
                number = len(equations) + 1
                equations.append(EquationUnit(
                    unit_id=f"{question['_unit_id']}.eq{number}",
                    unit_type="display_equation" if delimiter != "$" or standalone else "inline_equation",
                    text=expression.strip(), expression=expression.strip(), delimiter=delimiter,
                    parent_unit_id=parent_id or question["_unit_id"],
                    parent_subquestion_id=parent_id, location=location,
                    char_start=start, char_end=end,
                ))
        return equations


class FigureExtractor:
    """Create a figure unit from a parsed figure block."""

    def extract(self, question_id: str, block_index: int, block: dict[str, Any]) -> list[Unit]:
        figure = _mapping(block.get("figure"))
        path = figure.get("path", "") if figure else ""
        return [Unit(f"{question_id}.figure{block_index + 1}", "figure", str(path),
                     question_id, f"block[{block_index}]", metadata={"block_kind": block.get("kind")})]


class TableExtractor:
    """Extract a table layout unit followed by individually addressable cells."""

    def extract(self, question_id: str, block_index: int, block: dict[str, Any]) -> list[Unit]:
        table_id = f"{question_id}.table{block_index + 1}"
        text = str(block.get("text", ""))
        rows = TABLE_ROW.findall(text)
        widths = [len(TABLE_CELL.findall(row)) for row in rows]
        result: list[Unit] = [TableUnit(
            table_id, "table", "<table>", question_id, f"block[{block_index}]",
            row_widths=widths,
        )]
        for cell_index, raw_cell in enumerate(TABLE_CELL.findall(text)):
            value = html.unescape(re.sub(r"<[^>]+>", "", raw_cell)).strip()
            result.append(TableCellUnit(
                f"{table_id}.cell{cell_index + 1}", "table_cell", value, table_id,
                f"block[{block_index}].cell[{cell_index}]", cell_index=cell_index,
            ))
        return result


class ChoiceExtractor:
    """Build a choice unit while retaining its label and optional figure path."""

    def extract(self, question_id: str, block_index: int, block: dict[str, Any]) -> list[Unit]:
        figure = _mapping(block.get("figure"))
        text = str(block.get("text", ""))
        if figure:
            text = " ".join(part for part in (text, str(figure.get("path", ""))) if part)
        return [Unit(f"{question_id}.block{block_index + 1}", "choice", text,
                     question_id, f"block[{block_index}]", str(block.get("label", "")))]


class TextBlockExtractor:
    """Build ordinary text, statement, and sub-question content units."""

    def extract(self, question_id: str, block_index: int, block: dict[str, Any]) -> list[Unit]:
        kind = str(block.get("kind", "unknown"))
        label = str(block.get("label", ""))
        text = " ".join(part for part in (label, str(block.get("text", ""))) if part).strip()
        return [Unit(f"{question_id}.block{block_index + 1}", kind, text,
                     question_id, f"block[{block_index}]", label)]


class BlockExtractor:
    """Dispatch parsed blocks and exclude sub-questions already indexed separately."""

    def __init__(self, figure=None, table=None, choice=None, text=None):
        self.figure = figure or FigureExtractor()
        self.table = table or TableExtractor()
        self.choice = choice or ChoiceExtractor()
        self.text = text or TextBlockExtractor()

    def extract(self, question: dict[str, Any], block_index: int, block: Any) -> list[Unit]:
        block = _mapping(block)
        kind = block.get("kind", "unknown")
        if kind == "sub_question":
            return []
        question_id = question["_unit_id"]
        if kind == "figure":
            return self.figure.extract(question_id, block_index, block)
        if block.get("figure"):
            figure_units = self.figure.extract(question_id, block_index, {
                **block, "kind": "figure",
            })
            if kind == "choice":
                return [*figure_units, *self.choice.extract(question_id, block_index, block)]
            return figure_units
        if kind == "table":
            return self.table.extract(question_id, block_index, block)
        if kind == "choice":
            return self.choice.extract(question_id, block_index, block)
        return self.text.extract(question_id, block_index, block)


class DocumentUnitBuilder:
    """Assemble typed extractors into a per-question document hierarchy."""

    def __init__(self, questions=None, subquestions=None, equations=None, blocks=None):
        self.questions = questions or QuestionExtractor()
        self.subquestions = subquestions or SubQuestionExtractor()
        self.equations = equations or EquationExtractor()
        self.blocks = blocks or BlockExtractor()

    def build(self, document: Any) -> DocumentUnitIndex:
        question_records = self.questions.extract(document)
        groups = {}
        question_units = []
        for question in question_records:
            question_unit = self.questions.to_unit(question)
            subquestions = self.subquestions.extract(question)
            equations = self.equations.extract(question, subquestions)
            content = []
            for index, block in enumerate(question.get("blocks", [])):
                content.extend(self.blocks.extract(question, index, block))
            groups[question_unit.unit_id] = QuestionUnitGroup(
                question_unit, subquestions, equations, content, question,
            )
            question_units.append(question_unit)
        return DocumentUnitIndex(question_units, groups)


class UnitExtractor:
    """Public extraction service returning a typed ``DocumentUnitIndex``."""

    def __init__(self, questions=None, subquestions=None, equations=None, blocks=None):
        self.builder = DocumentUnitBuilder(questions, subquestions, equations, blocks)

    def extract(self, document: Any) -> DocumentUnitIndex:
        return self.builder.build(document)


def flatten_questions(document: Any) -> list[dict[str, Any]]:
    """Compatibility wrapper returning legacy flattened question dictionaries."""
    return QuestionExtractor().extract(document)


def document_units(document: Any):
    """Compatibility wrapper returning ``(questions, grouped legacy dictionaries)``."""
    index = UnitExtractor().extract(document)
    serialized = index.to_dict()
    return flatten_questions(document), serialized["groups"]


def content_units(question: dict[str, Any]):
    """Compatibility wrapper extracting units for one flattened question."""
    question = dict(question)
    question.setdefault("_unit_id", "s1.q1")
    question.setdefault("_ordinal", 1)
    question.setdefault("_section_title", "")
    question_unit = QuestionExtractor().to_unit(question)
    subquestions = SubQuestionExtractor().extract(question)
    equations = EquationExtractor().extract(question, subquestions)
    content = []
    block_extractor = BlockExtractor()
    for index, block in enumerate(question.get("blocks", [])):
        content.extend(block_extractor.extract(question, index, block))
    return ([question_unit.to_dict(), *[unit.to_dict() for unit in subquestions],
             *[unit.to_dict() for unit in content]],
            [unit.to_dict() for unit in equations])


def child_units(question: dict[str, Any]):
    """Compatibility wrapper returning sub-question and equation dictionaries."""
    units, equations = content_units(question)
    subquestions = [unit for unit in units if unit.get("unit_type") == "sub_question"]
    return subquestions, equations
