from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional


class SpanKind(Enum):
    TEXT = "text"
    INLINE_MATH = "inline_math"
    DISPLAY_MATH = "display_math"
    TABLE = "table"
    FIGURE = "figure"
    OTHER_MARKUP = "other_markup"


@dataclass(frozen=True)
class MarkdownSpan:
    text: str
    kind: SpanKind
    start: int
    end: int

@dataclass
class Figure:
    """Path to an image referenced by an exam block."""
    path: str


@dataclass
class Block:
    """One ordered content item belonging to a question."""
    kind: str
    text: str = ""
    label: str = ""
    figure: Optional[Figure] = None
    follows_sub_question: Optional[str] = None


@dataclass
class Question:
    """Numbered question with its stem and ordered content blocks."""
    number: int
    stem: str
    blocks: list[Block] = field(default_factory=list)

    def get_blocks(self, kind: str) -> list[Block]:
        """Return blocks of ``kind`` in document order."""
        return [block for block in self.blocks if block.kind == kind]

    @property
    def choices(self): return self.get_blocks("choice")
    @property
    def sub_questions(self): return self.get_blocks("sub_question")
    @property
    def statements(self): return self.get_blocks("statement")
    @property
    def tables(self): return self.get_blocks("table")
    @property
    def figures(self): return self.get_blocks("figure")
    @property
    def other_text(self): return self.get_blocks("text")
    @property
    def kind(self):
        """Infer the broad question kind from its choices and stem."""
        if self.choices:
            return "choice"
        return "fill_in_blank" if "___" in self.stem else "free_response"


@dataclass
class Section:
    """A titled group of questions in source order."""
    title: str
    questions: list[Question] = field(default_factory=list)


@dataclass
class Exam:
    """Parsed exam hierarchy; ``asdict`` preserves the legacy JSON shape."""
    title: str = ""
    sections: list[Section] = field(default_factory=list)

    def all_questions(self) -> list[Question]:
        """Flatten section questions without changing reading order."""
        return [question for section in self.sections for question in section.questions]


@dataclass(frozen=True)
class SubQuestionLabel:
    """Normalized label attached to a sub-question."""
    value: str


@dataclass
class Unit:
    """Base aligned unit shared by question, block, table, and equation records."""
    unit_id: str
    unit_type: str
    text: str = ""
    parent_unit_id: str | None = None
    location: str | None = None
    label: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this unit while flattening optional metadata into its record."""
        result = asdict(self)
        metadata = result.pop("metadata", {})
        result.update(metadata)
        if not result.get("label"):
            result.pop("label", None)
        return result


@dataclass
class QuestionUnit(Unit):
    """Question stem unit carrying printed number and document ordinal."""
    number: int | None = None
    ordinal: int = 0
    section: str = ""


@dataclass
class SubQuestionUnit(Unit):
    """Labeled sub-question unit with its source block index."""
    label: str = ""
    block_index: int = 0


@dataclass
class EquationUnit(Unit):
    """Math expression with delimiter and source offsets."""
    expression: str = ""
    delimiter: str = "$"
    parent_subquestion_id: str | None = None
    char_start: int = 0
    char_end: int = 0


@dataclass
class TableUnit(Unit):
    """Table placeholder and row-width structure."""
    row_widths: list[int] = field(default_factory=list)


@dataclass
class TableCellUnit(Unit):
    """Text of one table cell and its zero-based position."""
    cell_index: int = 0


@dataclass
class QuestionUnitGroup:
    """All indexed units associated with one question."""
    question: QuestionUnit
    sub_questions: list[SubQuestionUnit] = field(default_factory=list)
    equations: list[EquationUnit] = field(default_factory=list)
    content_units: list[Unit] = field(default_factory=list)
    source_question: dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentUnitIndex:
    """Document-order question list and grouped unit hierarchy."""
    questions: list[QuestionUnit] = field(default_factory=list)
    groups: dict[str, QuestionUnitGroup] = field(default_factory=dict)

    def get(self, unit_id: str) -> Unit | None:
        """Find a unit by ID across all question groups."""
        for group in self.groups.values():
            candidates = [group.question, *group.sub_questions, *group.equations, *group.content_units]
            for unit in candidates:
                if unit.unit_id == unit_id:
                    return unit
        return None

    def all_units(self) -> list[Unit]:
        """Return units in question order, including nested equations and table cells."""
        units: list[Unit] = []
        for group in self.groups.values():
            units.extend([group.question, *group.sub_questions, *group.equations, *group.content_units])
        return units

    def to_dict(self) -> dict[str, Any]:
        """Serialize as the legacy ``(questions, groups)``-style mapping."""
        return {
            "questions": [question.to_dict() for question in self.questions],
            "groups": {
                key: {
                    "question": group.question.to_dict(),
                    "sub_questions": [unit.to_dict() for unit in group.sub_questions],
                    "display_equations": [unit.to_dict() for unit in group.equations if unit.unit_type == "display_equation"],
                    "equations": [unit.to_dict() for unit in group.equations],
                    "content_units": [unit.to_dict() for unit in group.content_units],
                    "source_question": group.source_question,
                }
                for key, group in self.groups.items()
            },
        }


class AlignmentOperation(Enum):
    """Outcome category for one OCR/reference unit pair."""
    MATCH = "match"
    OCR_ONLY = "ocr_only"
    GOLD_ONLY = "gold_only"
    EXCLUDED_LOW_SIMILARITY = "excluded_low_similarity"


@dataclass(frozen=True)
class UnitAlignment:
    """Typed alignment result with a dictionary form matching legacy reports."""
    unit_type: str
    ocr_unit_id: str | None
    gold_unit_id: str | None
    operation: str
    match_method: str
    comparison_method: str
    similarity: float
    excluded: bool
    ocr_parent_id: str | None = None
    gold_parent_id: str | None = None
    ocr_location: str | None = None
    gold_location: str | None = None
    ocr_table_row_widths: list[int] | None = None
    gold_table_row_widths: list[int] | None = None
    ocr_label: str | None = None
    gold_label: str | None = None
    ocr_text: str | None = None
    gold_text: str | None = None
    used_parent_fallback: bool = False
    similarity_backend: str = ""
    count_in_metrics: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Return the established alignment-report schema."""
        return asdict(self)


@dataclass(frozen=True)
class SequenceRecord:
    """One token or character and the content category it belongs to."""
    token: str
    category: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class TokenRecord:
    """Tokenizer output token and its stable content category."""
    token: str
    category: str

    def to_dict(self) -> dict[str, str]:
        return {"token": self.token, "category": self.category}


@dataclass(frozen=True)
class MathSpan:
    """One delimited equation and its offsets in the original text."""
    expression: str
    delimiter: str
    start: int
    end: int


@dataclass(frozen=True)
class TokenizerConfig:
    """Options controlling math delimiter inclusion and supported token patterns."""
    include_math_delimiters: bool = True


@dataclass(frozen=True)
class AlignmentEdit:
    """One insertion, deletion, substitution, or optionally retained match."""
    operation: str
    category: str | None
    gold: str | None
    ocr: str | None
    gold_index: int | None
    ocr_index: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AlignmentResult:
    """Edit path plus total edit distance and reference sequence length."""
    edits: list[AlignmentEdit]
    distance: int
    reference_length: int


@dataclass(frozen=True)
class UnitComparison:
    """Token and character comparison results for one aligned unit pair."""
    token_alignment: list[dict[str, Any]]
    token_errors: list[dict[str, Any]]
    unaligned_tokens: list[dict[str, Any]]
    token_edit_distance: int
    gold_token_count: int
    character_errors: list[dict[str, Any]]
    character_edit_distance: int
    gold_character_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
