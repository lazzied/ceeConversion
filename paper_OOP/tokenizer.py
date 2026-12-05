"""Reusable text, LaTeX, character, and media tokenization services."""

from __future__ import annotations

import re
from typing import Any

from paper_OOP.dataclasses import MathSpan, SequenceRecord, TokenRecord, TokenizerConfig


CJK_CHAR = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
LATIN_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:['’][A-Za-zÀ-ÖØ-öø-ÿ]+)?")
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
MATH_ATOM = re.compile(r"\\[A-Za-z]+|\\.|[A-Za-z]|\d|[^\s]")


class MathSpanExtractor:
    """Find supported math spans once for token and character processing.

    Delimiters are checked longest-first. Escaped dollar signs remain ordinary
    text. Each result records the expression without delimiters and offsets
    including delimiters, so callers can preserve source positions.
    """
    _OPENERS = ("$$", r"\[", "$")

    @staticmethod
    def _escaped(text: str, index: int) -> bool:
        backslashes = 0
        index -= 1
        while index >= 0 and text[index] == "\\":
            backslashes += 1
            index -= 1
        return backslashes % 2 == 1

    def extract(self, text: str) -> list[MathSpan]:
        """Return matched ``$...$``, ``$$...$$``, and ``\\[...\\]`` spans.

        Unclosed delimiters are left as text. A display delimiter cannot be
        mistaken for two adjacent inline delimiters.
        """
        text = str(text or "")
        spans = []
        index = 0
        while index < len(text):
            if text.startswith(r"\[", index) and not self._escaped(text, index):
                opener, closer = r"\[", r"\]"
            elif text.startswith("$$", index) and not self._escaped(text, index):
                opener, closer = "$$", "$$"
            elif text[index] == "$" and not self._escaped(text, index) and not text.startswith("$$", index):
                opener, closer = "$", "$"
            else:
                index += 1
                continue
            close_at = index + len(opener)
            matched = False
            while close_at < len(text):
                found = text.find(closer, close_at)
                if found < 0:
                    break
                if not self._escaped(text, found):
                    spans.append(MathSpan(text[index + len(opener):found], opener, index, found + len(closer)))
                    index = found + len(closer)
                    matched = True
                    break
                close_at = found + len(closer)
            if not matched:
                index += len(opener)
        return spans


class TextTokenizer:
    """Tokenize prose into CJK characters, Latin words, numbers, and punctuation."""

    def tokenize(self, text: str) -> list[TokenRecord]:
        """Return whitespace-free text tokens with legacy category names."""
        result, index = [], 0
        while index < len(text):
            if text[index].isspace():
                index += 1
                continue
            cjk = CJK_CHAR.match(text, index)
            latin = LATIN_WORD.match(text, index)
            number = NUMBER.match(text, index)
            match = cjk or latin or number
            if match:
                category = "cjk_text" if cjk else "latin_text" if latin else "other_text"
                result.append(TokenRecord(match.group(0), category))
                index = match.end()
            else:
                result.append(TokenRecord(text[index], "other_text"))
                index += 1
        return result


class MathTokenizer:
    """Split LaTeX expressions into syntax delimiters and math atoms."""

    def __init__(self, config: TokenizerConfig | None = None):
        self.config = config or TokenizerConfig()

    def tokenize(self, expression: str, *, include_delimiters: bool | None = None,
                 delimiter: str = "$") -> list[TokenRecord]:
        """Tokenize expression contents, optionally adding syntax delimiters.

        Commands (for example ``\\alpha``), variables, digits, operators, and
        punctuation each remain separate math atoms, matching the legacy output.
        """
        include = self.config.include_math_delimiters if include_delimiters is None else include_delimiters
        result = []
        if include:
            opening, closing = (r"\[", r"\]") if delimiter == r"\[" else (delimiter, delimiter)
            result.append(TokenRecord(opening, "math_syntax"))
        result.extend(TokenRecord(match.group(0), "math") for match in MATH_ATOM.finditer(expression))
        if include:
            result.append(TokenRecord(closing, "math_syntax"))
        return result


class CharacterTokenizer:
    """Return visible characters, marking math and prose scripts separately."""

    def __init__(self, span_extractor: MathSpanExtractor | None = None):
        self.span_extractor = span_extractor or MathSpanExtractor()

    def tokenize(self, text: str) -> list[TokenRecord]:
        """Split text into non-whitespace character records.

        CJK and ASCII Latin letters receive their legacy classes outside math;
        every character inside math, including its delimiters, is ``math``.
        """
        text = str(text or "")
        result, cursor = [], 0
        for span in self.span_extractor.extract(text):
            result.extend(self._text_characters(text[cursor:span.start]))
            result.extend(TokenRecord(char, "math") for char in text[span.start:span.end] if not char.isspace())
            cursor = span.end
        result.extend(self._text_characters(text[cursor:]))
        return result

    @staticmethod
    def _text_characters(text: str) -> list[TokenRecord]:
        result = []
        for char in text:
            if char.isspace():
                continue
            if CJK_CHAR.fullmatch(char):
                category = "cjk_text"
            elif char.isascii() and char.isalpha():
                category = "latin_text"
            else:
                category = "other_text"
            result.append(TokenRecord(char, category))
        return result


class MediaTokenizer:
    """Represent figures and tables as single structural placeholder tokens."""

    @staticmethod
    def tokenize_table() -> list[TokenRecord]:
        return [TokenRecord("<table>", "table")]

    @staticmethod
    def tokenize_figure(path: str) -> list[TokenRecord]:
        return [TokenRecord(f"<FIGURE:{path}>", "figure")]


class ContentTokenizer:
    """Tokenize mixed Markdown by routing prose and equations to their tokenizers."""

    def __init__(self, span_extractor=None, text=None, math=None, character=None, media=None):
        self.span_extractor = span_extractor or MathSpanExtractor()
        self.text = text or TextTokenizer()
        self.math = math or MathTokenizer()
        self.character = character or CharacterTokenizer(self.span_extractor)
        self.media = media or MediaTokenizer()

    def tokenize(self, text: str) -> list[TokenRecord]:
        """Tokenize prose and each delimited equation while retaining source order."""
        text = str(text or "")
        records, cursor = [], 0
        for span in self.span_extractor.extract(text):
            records.extend(self.text.tokenize(text[cursor:span.start]))
            records.extend(self.math.tokenize(span.expression, delimiter=span.delimiter))
            cursor = span.end
        records.extend(self.text.tokenize(text[cursor:]))
        return records

    def tokenize_unit(self, unit: dict) -> list[TokenRecord]:
        """Tokenize a unit using its type to choose prose, math, or media rules."""
        kind, text = unit.get("unit_type"), str(unit.get("text", ""))
        if kind == "figure":
            return self.media.tokenize_figure(text) if text else []
        if kind == "table":
            return self.media.tokenize_table()
        if kind == "display_equation":
            return self.math.tokenize(text, delimiter="$$")
        return self.tokenize(text)

    def tokenize_characters(self, text: str) -> list[TokenRecord]:
        """Expose character-level tokenization through the shared span extractor."""
        return self.character.tokenize(text)

    def extract_display_equations(self, text: str) -> list[MathSpan]:
        """Return only display equations, including standalone single-dollar math."""
        spans = [span for span in self.span_extractor.extract(text) if span.delimiter != "$"]
        if not spans:
            stripped = str(text or "").strip()
            if len(stripped) > 2 and stripped.startswith("$") and stripped.endswith("$") and not stripped.startswith("$$"):
                start = str(text).find("$")
                spans = [MathSpan(stripped[1:-1], "$", start, start + len(stripped))]
        return spans


class UnitSequenceFactory:
    """Adapt tokenizer records into the sequence type expected by edit alignment."""

    def __init__(self, tokenizer: ContentTokenizer | None = None):
        self.tokenizer = tokenizer or ContentTokenizer()

    def token_sequence(self, unit: dict | None) -> list[SequenceRecord]:
        """Create the token-level sequence for a unit, or an empty list if absent."""
        if unit is None:
            return []
        return [SequenceRecord(item.token, item.category) for item in self.tokenizer.tokenize_unit(unit)]

    def character_sequence(self, unit: dict | None) -> list[SequenceRecord]:
        """Create the character-level sequence while preserving legacy unit rules."""
        if unit is None:
            return []
        kind, text = unit.get("unit_type"), str(unit.get("text", ""))
        if kind == "figure":
            records = self.tokenizer.media.tokenize_figure(text) if text else []
        elif kind == "table":
            records = self.tokenizer.media.tokenize_table()
        else:
            records = self.tokenizer.tokenize_characters(f"${text}$" if kind == "display_equation" else text)
        return [SequenceRecord(item.token, item.category) for item in records]


def tokenize_content(text: str) -> list[dict[str, str]]:
    """Legacy function wrapper returning mixed-content tokens as dictionaries."""
    return [record.to_dict() for record in ContentTokenizer().tokenize(text)]


def character_records(text: str) -> list[dict[str, str]]:
    """Legacy wrapper returning whitespace-free character records."""
    return [record.to_dict() for record in CharacterTokenizer().tokenize(text)]


def display_equations(text: str) -> list[dict[str, Any]]:
    """Legacy wrapper returning display equation text and source positions."""
    return [{"text": span.expression.strip(), "start": span.start, "end": span.end}
            for span in ContentTokenizer().extract_display_equations(text)]
