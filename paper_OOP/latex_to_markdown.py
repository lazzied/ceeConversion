"""Convert the supported gold exam TeX dialect into canonical Markdown."""

from __future__ import annotations
import html
import re
from pathlib import Path
from paper_OOP.normalize_markdown import MarkdownNormalizer


CIRCLED = {str(number): chr(0x2460 + number - 1) for number in range(1, 6)}


class LaTeXConverter:
    """Interface for one TeX construct converter."""

    def convert(self, content: str) -> str:
        """Convert a supported construct while preserving unsupported input.

        Example: a concrete converter can turn a source macro into Markdown.
        """
        raise NotImplementedError


class LaTeXGroupReader:
    """Read balanced brace groups without mistaking nested braces for endings."""

    def read(self, latex: str, start: int = 0) -> tuple[str, int]:
        """Return a group's content and the index immediately after its closing brace.

        Example: ``read("{a{b}}", 0)`` returns ``("a{b}", 6)``.
        """
        if start >= len(latex) or latex[start] != "{":
            raise ValueError("Expected opening brace")
        depth = 0
        for index in range(start, len(latex)):
            if latex[index] == "{":
                depth += 1
            elif latex[index] == "}":
                depth -= 1
                if depth == 0:
                    return latex[start + 1:index], index + 1
        raise ValueError("Unbalanced braces")


class FigureConverter(LaTeXConverter):
    """Convert source-specific image macros to shared includegraphics markup."""

    @staticmethod
    def make_figure(path: str) -> str:
        """Render an image path using the representation expected downstream.

        Example: ``make_figure(" plot.png ")`` returns
        ``r"\\includegraphics{plot.png}"``.
        """
        return rf"\includegraphics{{{path.strip()}}}"

    def convert(self, content: str) -> str:
        """Replace source image macros with includegraphics references.

        Example: ``r"\\choicebitmap{a.png}"`` becomes
        ``r"\\includegraphics{a.png}"``.
        """
        content = re.sub(
            r"\\choicebitmap(?:\[[^\]]*\])?\{([^}]*)\}",
            lambda match: self.make_figure(match.group(1)), content,
        )
        return re.sub(
            r"\\bitmapfigure(?:\[[^\]]*\])?\{([^}]*)\}",
            lambda match: "\n\n" + self.make_figure(match.group(1)) + "\n\n", content,
        )

    def normalize_includegraphics(self, markdown: str) -> str:
        """Remove optional includegraphics settings while retaining the path.

        Example: ``r"\\includegraphics[width=2cm]{a.png}"`` becomes
        ``r"\\includegraphics{a.png}"``.
        """
        return re.sub(
            r"\\includegraphics(?:\[[^\]]*\])?\{([^{}]+)\}",
            lambda match: self.make_figure(match.group(1)), markdown,
        )


class TableConverter(LaTeXConverter):
    """Convert basic tabular environments to HTML rows and cells."""

    def convert(self, content: str) -> str:
        """Convert tabular rows and ampersand-separated cells into HTML.

        Example: a one-row `tabular` with cells ``a & b`` becomes
        ``<table><tr><td>a</td><td>b</td></tr></table>``.
        """
        def render_table(match: re.Match) -> str:
            """Render one matched table body as ordered HTML rows and cells."""
            body = re.sub(r"\\(?:hline|toprule|midrule|bottomrule)", "", match.group(1))
            rows = re.split(r"\\\\(?:\s*\[[^\]]*\])?", body)
            rendered = ["<table>"]
            for row in rows:
                if not row.strip():
                    continue
                rendered.append("<tr>")
                for cell in row.split("&"):
                    cell = cell.replace(r"\fillinblank{}", "___")
                    cell = re.sub(r"\\text\{([^{}]*)\}", r"\1", cell)
                    rendered.append(f"<td>{cell.strip()}</td>")
                rendered.append("</tr>")
            rendered.append("</table>")
            return "\n\n" + "".join(rendered) + "\n\n"

        return re.sub(
            r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}",
            render_table, content, flags=re.S,
        )


class ChoiceConverter(LaTeXConverter):
    """Expand four-argument ``\\choices`` macros into labeled Markdown options."""

    def __init__(self, group_reader: LaTeXGroupReader | None = None):
        """Use an injected group reader, or create the default balanced reader.

        Example: ``ChoiceConverter().group_reader`` is a ``LaTeXGroupReader``.
        """
        self.group_reader = group_reader or LaTeXGroupReader()

    def convert(self, content: str) -> str:
        """Expand exactly four braced choices and leave malformed macros intact.

        Example: ``r"\\choices{one}{two}{three}{four}"`` becomes four lines
        labeled ``(A)`` through ``(D)``.
        """
        output, position = [], 0
        command = r"\choices"
        while True:
            command_at = content.find(command, position)
            if command_at < 0:
                output.append(content[position:])
                break
            output.append(content[position:command_at])
            cursor = command_at + len(command)
            options = []
            try:
                while len(options) < 4:
                    group_at = cursor + len(content[cursor:]) - len(content[cursor:].lstrip())
                    if group_at >= len(content) or content[group_at] != "{":
                        break
                    option, cursor = self.group_reader.read(content, group_at)
                    options.append(option.strip())
            except ValueError:
                # A malformed brace group is kept as source rather than dropped.
                options = []
            if len(options) != 4:
                # Keep malformed or unsupported commands intact.
                output.append(content[command_at:cursor] if cursor > command_at else command)
                position = cursor if cursor > command_at else command_at + len(command)
                continue
            output.append("\n\n" + "\n".join(
                f"({label}) {option}" for label, option in zip("ABCD", options)
            ) + "\n")
            position = cursor
        return "".join(output)


class ListConverter(LaTeXConverter):
    """Render the supported circlelist, enumerate, and itemize environments."""

    @staticmethod
    def _items(body: str) -> list[str]:
        """Extract item bodies in their original order.

        Example: ``_items(r"\\item first\\item second")`` returns
        ``["first", "second"]``.
        """
        return [item.strip() for item in body.split(r"\item")[1:]]

    def convert(self, content: str) -> str:
        """Convert circlelist, enumerate, and itemize environments.

        Example: the first two circle-list items become ``①`` and ``②`` lines.
        """
        def circle_list(match: re.Match) -> str:
            """Render circle-list items using circled-number labels."""
            lines = [
                f"{CIRCLED[str(number)]} {item}" if str(number) in CIRCLED else item
                for number, item in enumerate(self._items(match.group(1)), 1)
            ]
            return "\n\n" + "\n\n".join(lines) + "\n\n"

        def numbered_list(match: re.Match) -> str:
            """Render list items with consecutive parenthesized numbers."""
            lines = [f"({number}) {item}" for number, item in enumerate(self._items(match.group(1)), 1)]
            return "\n\n" + "\n\n".join(lines) + "\n\n"

        content = re.sub(r"\\begin\{circlelist\}(.*?)\\end\{circlelist\}", circle_list, content, flags=re.S)
        content = re.sub(r"\\begin\{enumerate\}(.*?)\\end\{enumerate\}", numbered_list, content, flags=re.S)
        return re.sub(r"\\begin\{itemize\}(.*?)\\end\{itemize\}", numbered_list, content, flags=re.S)


class MathSyntaxConverter(LaTeXConverter):
    """Translate source macros and math delimiters without changing equation content."""

    def convert(self, content: str) -> str:
        """Expand source macros and translate TeX math delimiters to Markdown.

        Example: ``r"\\(x+1\\)"`` becomes ``"$x+1$"``; ``\\[...\\]``
        becomes a display-math block.
        """
        content = re.sub(
            r"\\\(((?:\s*\\circled\{\d\}\s*)+)\\\)",
            lambda match: "".join(CIRCLED[digit] for digit in re.findall(r"\d", match.group(1)) if digit in CIRCLED),
            content,
        )
        content = re.sub(r"\\circled\{(\d)\}", lambda match: CIRCLED.get(match.group(1), match.group(0)), content)
        content = re.sub(r"\\bs\s*\{([^{}]*)\}", r"\\boldsymbol{\1}", content)
        content = re.sub(r"\\bs\s*([A-Za-z])", r"\\boldsymbol{\1}", content)
        content = re.sub(r"\\e(?![A-Za-z])", lambda _: r"\mathrm{e}", content)
        content = re.sub(r"\\i(?![A-Za-z])", "i", content)
        content = re.sub(
            r"\\\[\s*(.*?)\s*\\\]",
            lambda match: "\n\n$$\n" + match.group(1) + "\n$$\n\n", content, flags=re.S,
        )
        return re.sub(r"\\\(\s*(.*?)\s*\\\)", lambda match: "$" + match.group(1) + "$", content, flags=re.S)


class GoldTeXConverter:
    """Convert the supported exam document structure, then apply shared Markdown normalization."""

    def __init__(
        self,
        group_reader: LaTeXGroupReader | None = None,
        figure_converter: FigureConverter | None = None,
        table_converter: TableConverter | None = None,
        choice_converter: ChoiceConverter | None = None,
        list_converter: ListConverter | None = None,
        math_converter: MathSyntaxConverter | None = None,
        markdown_normalizer=None,
        *,
        keep_solutions: bool = False,
    ):
        """Configure conversion components, defaulting each omitted service.

        Example: pass a custom ``markdown_normalizer`` to control the final
        shared style-normalization stage.
        """
        self.group_reader = group_reader or LaTeXGroupReader()
        self.figure_converter = figure_converter or FigureConverter()
        self.table_converter = table_converter or TableConverter()
        self.choice_converter = choice_converter or ChoiceConverter(self.group_reader)
        self.list_converter = list_converter or ListConverter()
        self.math_converter = math_converter or MathSyntaxConverter()
        self.markdown_normalizer = markdown_normalizer or MarkdownNormalizer()
        self.keep_solutions = keep_solutions

    def clean_block(self, content: str, *, normalize: bool = True) -> str:
        """Convert one problem/answer/solution body, preserving source reading order.

        Example: ``clean_block(r"Find $x$. \\fillinblank{}")`` converts the
        fill-in macro to ``___`` and applies shared Markdown normalization.
        Set ``normalize=False`` to skip the style-normalization stage.
        """
        content = self.figure_converter.convert(content)
        content = self.table_converter.convert(content)
        content = self.list_converter.convert(content)
        content = self.choice_converter.convert(content)
        content = content.replace("（\\quad）", "（ ）")
        content = content.replace(r"\fillinblank{}", "___")
        content = content.replace(r"\begin{center}", "").replace(r"\end{center}", "")
        content = self.math_converter.convert(content)
        content = html.unescape(content)
        content = self.figure_converter.normalize_includegraphics(content)
        if normalize:
            content = self.markdown_normalizer.normalize(content)
        return content.strip()

    def convert(self, latex: str, *, keep_solutions: bool | None = None, normalize: bool = True) -> str:
        """Convert chapters, sections, problems, and optionally solutions in source order.

        Example: ``\\chapter{Algebra}`` followed by one problem produces a
        level-one heading and a numbered ``1.`` question. Solutions are omitted
        unless ``keep_solutions`` is enabled.
        """
        include_solutions = self.keep_solutions if keep_solutions is None else keep_solutions
        pattern = re.compile(
            r"\\chapter\{(?P<chapter>[^}]*)\}"
            r"|\\section\{(?P<section>[^}]*)\}"
            r"|\\begin\{problem\}(?P<problem>.*?)\\end\{problem\}"
            r"|\\begin\{answer\}(?P<answer>.*?)\\end\{answer\}"
            r"|\\begin\{solution\}(?P<solution>.*?)\\end\{solution\}",
            re.S,
        )
        parts, question_number = [], 0
        for match in pattern.finditer(latex):
            if match.group("chapter") is not None:
                parts.append("# " + match.group("chapter").strip())
            elif match.group("section") is not None:
                parts.append("## " + match.group("section").strip())
            elif match.group("problem") is not None:
                question_number += 1
                parts.append(f"{question_number}. " + self.clean_block(match.group("problem"), normalize=normalize))
            elif include_solutions and match.group("answer") is not None:
                parts.append("**答案：** " + self.clean_block(match.group("answer"), normalize=normalize))
            elif include_solutions and match.group("solution") is not None:
                parts.append("**解析：**\n\n" + self.clean_block(match.group("solution"), normalize=normalize))
        return "\n\n".join(parts).strip() + "\n"


def convert_tex(latex: str, keep_solutions: bool = False, *, normalize: bool = True) -> str:
    """Convert a complete TeX string through the default OOP service.

    Example: ``convert_tex(r"\\begin{problem}Text\\end{problem}")`` returns
    a Markdown question beginning with ``1.``.
    """
    return GoldTeXConverter(keep_solutions=keep_solutions).convert(latex, normalize=normalize)


def main(input_path: Path, output_path: Path, *, keep_solutions: bool = False) -> Path:
    """Convert a TeX file and write the resulting Markdown document.

    Example: ``main(Path("exam.tex"), Path("exam.md"))`` writes the
    converted document and returns the destination path.
    """
    source_path, destination = Path(input_path), Path(output_path)
    converted = convert_tex(source_path.read_text(encoding="utf-8"), keep_solutions=keep_solutions)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(converted, encoding="utf-8")
    return destination
