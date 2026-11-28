"""Object-oriented parser for ordered exam Markdown structure."""

from __future__ import annotations

import html
import json
import re
import unicodedata
from dataclasses import asdict
from pathlib import Path
from paper_OOP.dataclasses import Block, Exam, Figure, Question, Section

from paper_OOP.constants import CIRCLED
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class MarkdownBlockSplitter:
    """Split Markdown only at blank-line paragraph boundaries."""

    def split(self, markdown: str) -> list[str]:
        """Return non-empty trimmed paragraphs; tables and math stay intact."""
        return [part.strip() for part in re.split(r"\n\s*\n", markdown) if part.strip()]


class FigureParser:
    """Extract an includegraphics path from one block."""
    PATTERN = re.compile(r"\\includegraphics\{([^}]*)\}")

    def parse(self, text: str) -> Figure | None:
        match = self.PATTERN.search(text)
        return Figure(match.group(1)) if match else None


class TableParser:
    """Recognize HTML tables and convert Markdown pipe tables to HTML."""
    SEPARATOR = re.compile(r"^:?-{3,}:?$")

    def parse(self, text: str) -> str | None:
        if text.startswith("<table"):
            return text
        return self._convert_pipe_table(text)

    def _convert_pipe_table(self, text: str) -> str | None:
        lines = [line.strip() for line in text.splitlines() if "|" in line]
        if len(lines) < 2 or not all(line.startswith("|") and line.endswith("|") for line in lines):
            return None
        rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
        if len(rows) > 1 and rows[1] and all(
            self.SEPARATOR.fullmatch(cell.replace(" ", "")) for cell in rows[1]
        ):
            rows.pop(1)
        body = "".join(
            "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
            for row in rows
        )
        return f"<table>{body}</table>" if rows else None


class ChoiceParser:
    """Split valid A–H choice labels into choice records, preserving malformed text."""
    PATTERN = re.compile(r"(?:^|\n|\s{2,})\(([A-H])\)\s*")
    FIGURE_PATTERN = FigureParser.PATTERN

    def parse(self, block: str) -> list[Block]:
        matches = list(self.PATTERN.finditer(block))
        if not matches or block[:matches[0].start()].strip():
            return []
        labels = [match.group(1) for match in matches]
        if len(set(labels)) != len(labels):
            return []
        choices = []
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(block)
            text = block[match.end():end].strip()
            figure_match = self.FIGURE_PATTERN.search(text)
            if figure_match:
                remaining = (text[:figure_match.start()] + text[figure_match.end():]).strip()
                choices.append(Block("choice", label=match.group(1), text=remaining,
                                     figure=Figure(figure_match.group(1))))
            else:
                choices.append(Block("choice", text=text, label=match.group(1)))
        return choices


class SubQuestionParser:
    """Parse parenthesized Arabic, full-width, or Chinese numeral labels."""
    PATTERN = re.compile(r"^[（(]([0-9０-９]+|[一二三四五六七八九十]+)[)）]\s*(.*)$", re.S)

    def matches(self, text: str) -> re.Match[str] | None:
        return self.PATTERN.match(text)

    def parse(self, text: str) -> tuple[str, str]:
        match = self.matches(text)
        if not match:
            raise ValueError("Text does not begin with a supported sub-question label")
        label = match.group(1)
        if all(char.isdecimal() for char in label):
            label = "".join(str(unicodedata.digit(char)) for char in label)
        return label, match.group(2).strip()


class StatementParser:
    """Parse statements whose first character is a circled numeral."""
    def parse(self, text: str) -> Block | None:
        if text and text[0] in CIRCLED:
            return Block("statement", label=text[0], text=text[1:].strip())
        return None


class TextBlockParser:
    """Fallback parser for ordinary prose blocks."""
    def parse(self, text: str, follows_subquestion: str | None) -> Block:
        return Block("text", text=text, follows_sub_question=follows_subquestion)


class BlockParser:
    """Dispatch block parsing in the legacy priority order."""
    def __init__(self, figure_parser=None, table_parser=None, choice_parser=None,
                 subquestion_parser=None, statement_parser=None, text_parser=None):
        self.figure_parser = figure_parser or FigureParser()
        self.table_parser = table_parser or TableParser()
        self.choice_parser = choice_parser or ChoiceParser()
        self.subquestion_parser = subquestion_parser or SubQuestionParser()
        self.statement_parser = statement_parser or StatementParser()
        self.text_parser = text_parser or TextBlockParser()

    def parse(self, text: str, current_subquestion: str | None) -> tuple[list[Block], str | None]:
        # Figure detection is restricted to standalone image blocks so an image
        # embedded in an answer choice does not consume the whole choice group.
        if text.startswith(r"\includegraphics"):
            return [Block("figure", figure=self.figure_parser.parse(text),
                          follows_sub_question=current_subquestion)], current_subquestion
        table = self.table_parser.parse(text)
        if table is not None:
            return [Block("table", text=table, follows_sub_question=current_subquestion)], current_subquestion
        choices = self.choice_parser.parse(text)
        if choices:
            return choices, current_subquestion
        if self.subquestion_parser.matches(text):
            label, remainder = self.subquestion_parser.parse(text)
            return [Block("sub_question", label=label, text=remainder,
                          follows_sub_question=label)], label
        statement = self.statement_parser.parse(text)
        if statement:
            return [statement], current_subquestion
        return [self.text_parser.parse(text, current_subquestion)], current_subquestion


class QuestionParser:
    """Create questions from supported printed-number prefixes."""
    PATTERNS = (
        re.compile(r"^\s*(?:第\s*)?([0-9０-９]+)\s*[.．、]\s*"),
        re.compile(r"^\s*第\s*([0-9０-９]+)\s*题\s*[：:]?\s*"),
    )

    def parse_number_and_stem(self, text: str) -> tuple[int, str] | None:
        for pattern in self.PATTERNS:
            match = pattern.match(text)
            if match:
                digits = "".join(str(unicodedata.digit(char)) for char in match.group(1))
                return int(digits), text[match.end():].strip()
        return None

    def create(self, text: str) -> Question | None:
        parsed = self.parse_number_and_stem(text)
        return Question(*parsed) if parsed else None


class HeaderParser:
    """Read exam title and section headings without altering their text."""
    PAGE_NUMBER = re.compile(r"<!--\s*page_number:\s*\d+\s*-->")

    def parse_title(self, text: str) -> str | None:
        return text[2:].strip() if text.startswith("# ") and not text.startswith("## ") else None

    def parse_section(self, text: str) -> Section | None:
        return Section(text[3:].strip()) if text.startswith("## ") else None


class ExamMarkdownParser:
    """Parse Markdown in reading order into an ``Exam`` object graph."""
    def __init__(self, block_splitter=None, header_parser=None,
                 question_parser=None, block_parser=None):
        self.block_splitter = block_splitter or MarkdownBlockSplitter()
        self.header_parser = header_parser or HeaderParser()
        self.question_parser = question_parser or QuestionParser()
        self.block_parser = block_parser or BlockParser()

    def parse(self, markdown: str) -> Exam:
        exam, section, question = Exam(), None, None
        current_subquestion = None
        for text in self.block_splitter.split(markdown):
            if self.header_parser.PAGE_NUMBER.fullmatch(text):
                continue
            title = self.header_parser.parse_title(text)
            if title is not None:
                exam.title = title
                continue
            new_section = self.header_parser.parse_section(text)
            if new_section:
                section, question, current_subquestion = new_section, None, None
                exam.sections.append(section)
                continue
            new_question = self.question_parser.create(text)
            if new_question:
                if section is None:
                    section = Section("")
                    exam.sections.append(section)
                question, current_subquestion = new_question, None
                section.questions.append(question)
                continue
            if question is None:
                continue
            blocks, current_subquestion = self.block_parser.parse(text, current_subquestion)
            question.blocks.extend(blocks)
        return exam


class ExamSerializer:
    """Write exam data in the legacy ``asdict`` JSON representation."""
    def write(self, exam: Exam, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(exam), ensure_ascii=False, indent=2), encoding="utf-8")


def describe(question: Question) -> str:
    """Return a compact ordered summary of a question's block kinds and labels."""
    return " > ".join(
        f"{block.kind[:3]}({block.label})" if block.kind in {"sub_question", "statement", "choice"}
        else block.kind for block in question.blocks
    )


# Compatibility wrappers for callers migrating from paper.exam_segmentation.
_default_parser = ExamMarkdownParser()
parse_figure = FigureParser().parse
parse_choices = ChoiceParser().parse
split_blocks = MarkdownBlockSplitter().split
_question_number = QuestionParser().parse_number_and_stem
_markdown_table_html = TableParser()._convert_pipe_table
def segment(markdown: str) -> Exam:
    """Public API: parse Markdown into the exam section/question hierarchy."""
    return _default_parser.parse(markdown)


def parse_exam(markdown: str) -> Exam:
    """Compatibility alias for callers using the former parser function name."""
    return segment(markdown)


class ExamSegmentationCLI:
    """Parse gold and OCR Markdown files, print summaries, and write JSON."""
    def __init__(self, parser=None, serializer=None):
        self.parser = parser or ExamMarkdownParser()
        self.serializer = serializer or ExamSerializer()

    def run(self, gold_markdown_path: Path, ocr_markdown_path: Path,
            gold_output_path: Path, ocr_output_path: Path) -> None:
        for source, destination in ((Path(gold_markdown_path), Path(gold_output_path)),
                                    (Path(ocr_markdown_path), Path(ocr_output_path))):
            exam = self.parser.parse(source.read_text(encoding="utf-8"))
            print(f"\nProcessing: {source}\n{exam.title}")
            for section in exam.sections:
                print(f"  {section.title}: {len(section.questions)} questions")
                for question in section.questions:
                    print(f"    Q{question.number:<2} {question.kind:<13} {describe(question)}")
            self.serializer.write(exam, destination)
            print("Wrote", destination)


def main(gold_markdown_path=PROJECT_ROOT / "paper/example_01_exam_markdown.md",
         ocr_markdown_path=PROJECT_ROOT / "data/input/exam.md",
         gold_output_path=PROJECT_ROOT / "paper/results/segmentations/manual/reference.json",
         ocr_output_path=PROJECT_ROOT / "paper/results/segmentations/manual/ocr.json"):
    """Compatibility CLI for segmenting the default gold and OCR documents."""
    ExamSegmentationCLI().run(gold_markdown_path, ocr_markdown_path,
                              gold_output_path, ocr_output_path)


if __name__ == "__main__":
    main()
