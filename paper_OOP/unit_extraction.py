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

"""
Unit extraction turns one segmented exam into an alignment-ready hierarchy.

## Input

A segmented document containing:

```text
Exam
→ sections
→ questions
→ blocks
```

## Output

A question-keyed unit hierarchy:

```python
{
    "s1.q1": {
        "question": ...,
        "sub_questions": [...],
        "display_equations": [...],
        "content_units": [...],
        "source_question": ...
    }
}
```

## Pipeline

### 1. Flatten questions

`flatten_questions()` walks sections and assigns:

```text
s1.q1
s1.q2
s2.q1
```

It also adds:

- section title
- printed question number
- ordinal number
- stable unit ID

### 2. Extract subquestions

`SubQuestionExtractor` scans blocks with `kind == "sub_question"`.

Example:

```text
(1) 求通项公式
(2) 求前 n 项和
```

becomes:

```text
s1.q1.sub1.1
s1.q1.sub2.1
```

Repeated labels receive separate occurrence IDs.

### 3. Extract display equations

`EquationExtractor` scans:

- question stem
- ordinary blocks
- subquestion text

It finds:

- `$$...$$`
- `\[...\]`
- standalone `$...$`

Each equation receives:

```text
s1.q1.eq1
s1.q1.eq2
```

It records:

- parent question
- parent subquestion
- source location
- character offsets
- expression text
- inline/display type

### 4. Extract question unit

A question unit contains the stem:

```text
unit_type = question
unit_id = s1.q1
text = question stem
```

### 5. Extract content units

`BlockExtractor` converts ordered blocks into units:

- text → `text`
- statement → `statement`
- choice → `choice`
- figure → `figure`
- table → `table`
- table cells → `table_cell`

Subquestion blocks are excluded from ordinary content because they are represented separately.

## Example

```text
Question 1
Stem: 已知 $x>0$
Choices A–D
Two display equations
One figure
```

The resulting unit structure includes:

```text
s1.q1                     question
s1.q1.eq1                 display equation
s1.q1.eq2                 display equation
s1.q1.block1              choice A
s1.q1.block2              choice B
s1.q1.block3              choice C
s1.q1.block4              choice D
s1.q1.figure1             figure
```

## Table extraction

A table produces:

```text
s1.q1.table1
s1.q1.table1.cell1
s1.q1.table1.cell2
```

It also records:

- row count
- number of cells in each row
- cell index
- cell text
- table location

## Result

The unit index contains all units grouped by question:

```text
Question hierarchy
├── question
├── subquestions
├── display equations
└── content units
```

It is then passed to the unit matcher, alongside the same structure extracted from the reference document.

"""

def _mapping(value: Any) -> dict[str, Any]:
    """Turn one exam record into a regular dictionary.

    A record may be a Python dataclass (the exam structure produced by the
    Markdown parser) or a dictionary loaded from JSON. Dataclasses are copied
    into dictionaries; dictionaries are used as-is.
    """
    if isinstance(value, dict):
        return value
    return asdict(value) if is_dataclass(value) else {}


class QuestionExtractor:
    """Flatten sections and create stable question-level alignment records."""

    def extract(self, document: Any) -> list[dict[str, Any]]:
        """Collect questions from all sections into one ordered list.

        Here, “flatten” means removing the section nesting from the question
        list while keeping the original reading order. Each question also gets
        its section details, document position, and stable ``sN.qM`` ID.
        """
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
        """Create the alignable stem unit from one enriched question record."""
        return QuestionUnit(
            unit_id=question["_unit_id"], unit_type="question",
            text=str(question.get("stem", "")), number=question.get("number"),
            ordinal=question.get("_ordinal", 0), section=question.get("_section_title", ""),
        )


class SubQuestionExtractor:
    """Extract labeled sub-questions and disambiguate repeated labels."""

    def extract(self, question: dict[str, Any]) -> list[SubQuestionUnit]:
        """Find sub-question blocks and suffix repeated labels to make IDs unique."""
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
        """Return inline dollar-math spans as ``(start, end, expression, delimiter)``."""
        return [(m.start(), m.end(), m.group(1), "$") for m in INLINE_MATH.finditer(text)]

    def extract_display(self, text: str) -> list[tuple[int, int, str, str]]:
        """Return ``$$...$$`` and ``\\[...\\]`` spans with source offsets."""
        records = []
        for match in DISPLAY_MATH.finditer(text):
            expression = match.group(1) if match.group(1) is not None else match.group(2)
            delimiter = "$$" if match.group(1) is not None else r"\["
            records.append((match.start(), match.end(), expression, delimiter))
        return records

    def extract(self, question: dict[str, Any], subquestions: list[SubQuestionUnit]) -> list[EquationUnit]:
        """Extract equations from the stem and content blocks in source order.

        Display and inline delimiters are retained, IDs use ``sN.qM.eqK``, and
        ``follows_sub_question`` associates each expression with its subquestion.
        A block consisting only of single-dollar math is treated as display math
        for compatibility with the existing segmentation output.
        """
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
        """Create a figure unit whose ID reflects its original block position."""
        figure = _mapping(block.get("figure"))
        path = figure.get("path", "") if figure else ""
        return [Unit(f"{question_id}.figure{block_index + 1}", "figure", str(path),
                     question_id, f"block[{block_index}]", metadata={"block_kind": block.get("kind")})]


class TableExtractor:
    """Extract a table layout unit followed by individually addressable cells."""

    def extract(self, question_id: str, block_index: int, block: dict[str, Any]) -> list[Unit]:
        """Create one table unit and ordered cell units with row-width metadata."""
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
        """Create one choice unit, carrying an attached figure path in its text."""
        figure = _mapping(block.get("figure"))
        text = str(block.get("text", ""))
        if figure:
            text = " ".join(part for part in (text, str(figure.get("path", ""))) if part)
        return [Unit(f"{question_id}.block{block_index + 1}", "choice", text,
                     question_id, f"block[{block_index}]", str(block.get("label", "")))]


class TextBlockExtractor:
    """Build ordinary text, statement, and sub-question content units."""

    def extract(self, question_id: str, block_index: int, block: dict[str, Any]) -> list[Unit]:
        """Create a labeled content unit for prose, statements, or other block kinds."""
        kind = str(block.get("kind", "unknown"))
        label = str(block.get("label", ""))
        text = " ".join(part for part in (label, str(block.get("text", ""))) if part).strip()
        return [Unit(f"{question_id}.block{block_index + 1}", kind, text,
                     question_id, f"block[{block_index}]", label)]


class BlockExtractor:
    """Dispatch parsed blocks and exclude sub-questions already indexed separately."""

    def __init__(self, figure=None, table=None, choice=None, text=None):
        """Inject specialized block extractors or create their standard defaults."""
        self.figure = figure or FigureExtractor()
        self.table = table or TableExtractor()
        self.choice = choice or ChoiceExtractor()
        self.text = text or TextBlockExtractor()

    def extract(self, question: dict[str, Any], block_index: int, block: Any) -> list[Unit]:
        """Dispatch one source block and return its structural alignment units.

        Subquestion blocks are omitted because ``SubQuestionExtractor`` already
        indexes them. Tables expand to table plus cells; choice figures preserve
        both the figure unit and the labeled choice unit.
        """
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
        """Wire the extraction stages, allowing individual services to be replaced."""
        self.questions = questions or QuestionExtractor()
        self.subquestions = subquestions or SubQuestionExtractor()
        self.equations = equations or EquationExtractor()
        self.blocks = blocks or BlockExtractor()

    def build(self, document: Any) -> DocumentUnitIndex:
        """Build the typed document index by question, then by child unit type."""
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
    """Collect the parts of an exam into units that can be compared.

    Pipeline: read the exam and its sections → put questions into one ordered
    list and assign IDs → find subquestions → find inline and display equations
    and their parent questions → split remaining blocks into text, figure,
    table, choice, and table-cell units → group the results into a
    ``DocumentUnitIndex``. Input can be the exam data returned by the Markdown
    parser or a dictionary loaded from JSON. Use ``index.to_dict()`` when older
    code needs dictionaries.
    """

    def __init__(self, questions=None, subquestions=None, equations=None, blocks=None):
        """Configure the builder with optional custom extraction components."""
        self.builder = DocumentUnitBuilder(questions, subquestions, equations, blocks)

    def extract(self, document: Any) -> DocumentUnitIndex:
        """Return typed, grouped units for one parsed exam document."""
        return self.builder.build(document)


def flatten_questions(document: Any) -> list[dict[str, Any]]:
    """Compatibility wrapper returning legacy flattened question dictionaries.

    Use this where callers still need ``_unit_id``/``_ordinal`` mapping fields.
    """
    return QuestionExtractor().extract(document)


def document_units(document: Any):
    """Return the legacy ``(questions, groups)`` dictionaries for old consumers.

    New code should use ``UnitExtractor.extract`` and its typed index directly.
    """
    index = UnitExtractor().extract(document)
    serialized = index.to_dict()
    return flatten_questions(document), serialized["groups"]


def content_units(question: dict[str, Any]):
    """Return one question's legacy content-unit and equation lists.

    A missing ``_unit_id`` is defaulted to ``s1.q1`` for standalone use.
    """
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
    """Return only the subquestion and equation portions of a question record."""
    units, equations = content_units(question)
    subquestions = [unit for unit in units if unit.get("unit_type") == "sub_question"]
    return subquestions, equations
