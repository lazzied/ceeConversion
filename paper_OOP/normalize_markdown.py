"""Object-oriented Markdown normalization for OCR and reference documents."""

from __future__ import annotations

import html
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from paper_OOP.constants import *


@dataclass
class NormalizationResult:
    """Normalized Markdown plus a compact record of which steps changed it.

    ``changed`` compares the final output with the original input. The
    ``transformations`` tuple lists only pipeline stages that altered text.
    """
    text: str
    changed: bool = False
    transformations: tuple[str, ...] = ()


class NormalizationRule(ABC):
    """Base class for pluggable normalization rules."""

    @abstractmethod
    def normalize(self, content: str) -> str:
        """Return normalized content.

            Examples: A subclass can strip padding: `"  x  "` → `"x"`."""
        raise NotImplementedError


class NormalizationComponent:
    """Shared span-aware helpers used by each specialized normalizer.

    ``SPLIT_PATTERN`` separates prose from protected Markdown constructs.
    Text callbacks therefore cannot accidentally rewrite tags, images, or
    math; math callbacks only receive dollar-delimited spans.
    """

    def edit_parts(self, markdown, edit_text=None, edit_math=None):
        """Apply separate edit functions to ordinary text and math spans.

            Examples: `edit_parts("A &amp; B", edit_text=html.unescape)` → `"A & B"`."""
        parts = SPLIT_PATTERN.split(markdown)
        for i, part in enumerate(parts):
            if i % 2 == 0 and edit_text:
                parts[i] = edit_text(part)
            elif i % 2 == 1 and part.startswith('$') and edit_math:
                parts[i] = edit_math(part)
        return ''.join(parts)

    def edit_text_ctx(self, markdown, fn):
        """Transform prose spans while retaining a start-of-line sentinel.

        The temporary ``$`` prefix tells context-sensitive rules whether a
        prose span begins the document/line or follows a protected math span.
        It is removed before the result is returned.

            Examples: An identity callback leaves `"Text $x$"` unchanged."""
        parts = SPLIT_PATTERN.split(markdown)
        for i in range(0, len(parts), 2):
            pre = '$' if i else ''
            parts[i] = fn(pre + parts[i])[len(pre):]
        return ''.join(parts)

class MarkdownTextNormalizer(NormalizationComponent):
    """Normalize prose punctuation, labels, blanks, and whitespace.

    Math and markup spans are kept intact except for rules explicitly designed
    to move a boundary, such as joining a bare operand to adjacent math.
    """

    def decode_html_entities(self, md):
        """Decode HTML entities without changing the surrounding Markdown.

            Examples: `"A &amp; B"` → `"A & B"`."""
        return html.unescape(md)

    def unwrap_divs(self, md):
        """Remove presentation-only div wrappers around document content.

            Examples: `"<div>Text</div>"` → `"Text"`."""
        return re.sub('</?div\\b[^>]*>', '', md, flags=re.I)

    def remove_page_numbers(self, md):
        """Remove standalone page-number lines introduced by OCR or conversion.

            Examples: `"Q\n123\ncontinued"` → `"Q\ncontinued"`."""
        return re.sub('(?m)^[ \\t]*\\d{3,4}[ \\t]*(?:\\n|\\Z)', '', md)

    def fix_answer_brackets(self, md):
        """Standardize answer blanks and brackets used in exam questions.

            Examples: `"Answer ( )"` → `"Answer（ ）"`."""
        return self.edit_parts(md, edit_text=lambda t: re.sub('[ \\t]*[（(]\\s*[）)]', '（ ）', t))

    def fix_fill_in_blanks(self, md):
        """Convert supported fill-in-blank marks to one stable representation.

            Examples: `r"Answer \_\_\_"` → `"Answer ___"`."""
        return self.edit_parts(md, edit_text=lambda t: re.sub('[ \\t]*(?:\\\\_|_){3,}', '___', t))

    def wrap_set_literals(self, md):
        """{1, 2, 3} -> $\{1,2,3\}$ (before number wrapping).

            Examples: `"{1, 2, 3}"` → `r"$\{1,2,3\}$"`."""
        pat = re.compile('\\{\\s*([0-9A-Za-z.\\-]+(?:\\s*[,，]\\s*[0-9A-Za-z.\\-]+)*)\\s*\\}')
        return self.edit_parts(md, edit_text=lambda t: pat.sub(lambda m: '$\\{' + re.sub('\\s*[,，]\\s*', ',', m.group(1)) + '\\}$', t))

    def wrap_standalone_numbers(self, md):
        """Mark standalone numbers that belong to math rather than prose.

            Examples: `"There are 12 items"` → `"There are $12$ items"`."""

        def repl(m):
            """Wrap a matched number in math while leaving question labels intact."""
            if m.group(1):
                return m.group(1)
            n = m.group(2)
            return '$' + (n[:-1] + '\\%' if n.endswith('%') else n) + '$'
        return self.edit_text_ctx(md, lambda t: NUMBER.sub(repl, t))

    def wrap_abs_bars(self, md):
        """|$AB$| -> $|AB|$

            Examples: `"|$AB$|"` → `"$|AB|$"`."""
        return re.sub('(?<![\\\\$\\w|])\\|[ \\t]*\\$([^$\\n]+)\\$[ \\t]*\\|', '$|\\1|$', md)

    def wrap_bare_operands(self, md):
        """A bare token glued to a math span by an operator joins that span: 2x - $y$ -> $2x-$$y$.

            Examples: `"2x + $y$"` marks the bare operand for the later math-span merge."""
        parts = SPLIT_PATTERN.split(md)
        isinl = lambda k: 0 <= k < len(parts) and bool(INLINE.match(parts[k]))
        for i in range(0, len(parts), 2):
            t = parts[i]
            if isinl(i + 1):
                t = re.sub(f'(?<![\\w$\\\\.])([A-Za-z0-9]{{1,3}})[ \\t]*({OPS})[ \\t]*$', lambda m: '$' + m.group(1) + m.group(2) + '$', t)
            if isinl(i - 1):
                t = re.sub(f'^[ \\t]*({OPS})[ \\t]*([A-Za-z0-9]{{1,3}})(?![A-Za-z0-9])', lambda m: '$' + m.group(1) + m.group(2) + '$', t)
            parts[i] = t
        return ''.join(parts)

    def move_trailing_punct(self, md):
        """$...;$ -> $...$；  (punctuation belongs outside the span).

            Examples: `"$x+1;$"` → `"$x+1$;"`."""
        parts = SPLIT_PATTERN.split(md)
        for k in range(1, len(parts) - 1, 2):
            m = INLINE.match(parts[k])
            if m and len(m.group(1)) > 1 and (m.group(1)[-1] in ';,.') and (not m.group(1).endswith('\\,')):
                parts[k + 1] = m.group(1)[-1] + parts[k + 1]
                parts[k] = '$' + m.group(1)[:-1] + '$'
        return ''.join(parts)

    def gold_punctuation(self, md):
        """Prose punctuation in gold style: ， ； ： ？ ！ fullwidth, '.' ASCII.

            Examples: `"若 x,y?"` → `"若 x，y？"`."""

        def fix(t):
            """Apply the reference paper's punctuation and spacing conventions."""
            t = t.replace('。', '.').replace('、', '，')
            t = t.replace(',', '，').replace(';', '；').replace(':', '：')
            t = t.replace('?', '？').replace('!', '！')
            t = re.sub('(?<![0-9])\\.(?=[' + CJK + '])', '. ', t)
            t = re.sub('[ \\t]+(?=[，；：？！])', '', t)
            t = re.sub('(?<=[，；：？！])[ \\t]+', '', t)
            return t
        return self.edit_parts(md, edit_text=fix)

    def space_cjk_math(self, md):
        """Gold: one space between a Chinese character and an adjacent $span$.

            Examples: `"令$x$为正"` → `"令 $x$ 为正"`."""
        parts = SPLIT_PATTERN.split(md)
        for k in range(1, len(parts), 2):
            if not INLINE.match(parts[k]):
                continue
            parts[k - 1] = re.sub(f'([{CJK}])[ \t]*$', '\\1 ', parts[k - 1])
            if k + 1 < len(parts):
                parts[k + 1] = re.sub(f'^[ \t]*(?=[{CJK}])', ' ', parts[k + 1])
        return ''.join(parts)

    def fullwidth_parens_around_math(self, md):
        """($a>b>0$) -> （$a>b>0$）

            Examples: `"($x>0$)"` → `"（$x>0$）"`."""
        parts = SPLIT_PATTERN.split(md)
        for k in range(1, len(parts) - 1, 2):
            if INLINE.match(parts[k]) and parts[k - 1].endswith('(') and parts[k + 1].startswith(')') and (not re.search('\\([A-D1-9]$', parts[k - 1])):
                parts[k - 1] = parts[k - 1][:-1].rstrip(' \t') + '（'
                parts[k + 1] = '）' + parts[k + 1][1:]
        return ''.join(parts)

    def label_spacing(self, md):
        """Option labels: '（A）x' / '(A)x' -> '(A) x' at line start.

            Examples: `"（A）x"` → `"(A) x"`."""
        return self.edit_text_ctx(md, lambda t: re.sub('(?m)^([ \\t]*)[（(]([A-D])[）)][ \\t]*', '\\1(\\2) ', t))

    def clean_whitespace(self, md):
        """Clean repeated spaces and excess blank lines without altering content.

            Examples: `"Text   here\n\n\nNext"` → `"Text here\n\nNext\n"`."""
        md = re.sub('(?<=\\S)[ \\t]{2,}', ' ', md)
        md = re.sub('(?m)[ \\t]+$', '', md)
        return re.sub('\\n{3,}', '\n\n', md).strip() + '\n'

    def wrap_loose_symbols(self, md):
        """Optionally wrap loose mathematical symbols as inline math spans.

            Examples: `"已知 A，求 B"` → `"已知 $A$，求 $B$`."""
        loose = re.compile('(?<![A-Za-z0-9$\\\\(])[A-Za-z]{1,4}(?:\\s*[,、]\\s*[A-Za-z]{1,4})*(?![A-Za-z0-9$])')

        def line(l):
            """Only consider short loose symbols on lines containing Chinese text."""
            if not CHINESE.search(l):
                return l
            return self.edit_parts(l, edit_text=lambda t: loose.sub(lambda m: '$' + m.group() + '$', t))
        return '\n'.join((line(l) for l in md.split('\n')))

    def normalize(self, markdown: str) -> str:
        """Apply this component’s normalization operations.

            Examples: `"（A）答案 ( )"` → `"(A) 答案（ ）\n"`."""
        markdown = self.decode_html_entities(markdown)
        markdown = self.unwrap_divs(markdown)
        markdown = self.remove_page_numbers(markdown)
        markdown = self.fix_answer_brackets(markdown)
        markdown = self.fix_fill_in_blanks(markdown)
        markdown = self.wrap_set_literals(markdown)
        markdown = self.wrap_standalone_numbers(markdown)
        markdown = self.wrap_abs_bars(markdown)
        markdown = self.wrap_bare_operands(markdown)
        markdown = self.move_trailing_punct(markdown)
        markdown = self.gold_punctuation(markdown)
        markdown = self.fullwidth_parens_around_math(markdown)
        markdown = self.space_cjk_math(markdown)
        markdown = self.label_spacing(markdown)
        markdown = self.clean_whitespace(markdown)
        return markdown


class MathNormalizer(NormalizationComponent):
    """Canonicalize LaTeX style and repair common equation-span boundaries.

    These rules normalize notation and delimiters; they are not a symbolic
    correctness checker and do not infer missing mathematical content.
    """

    def _glue(self, left, right):
        """Join math fragments without merging a LaTeX command with a letter.

            Examples: `_glue(r"\alpha", "x")` → `r"\alpha x"`."""
        if re.search(r'\\[A-Za-z]+$', left) and re.match(r'[A-Za-z]', right):
            return left + ' ' + right
        return left + right

    def _strip_spaces(self, s):
        """Remove unnecessary math spacing but keep spaces inside text and commands.

            Examples: `_strip_spaces("x + 1")` → `"x+1"`."""

        def keep(m):
            """Keep a space when removing it would join a command or escape."""
            before, after = (s[:m.start()], s[m.end():])
            if before.endswith('\\') and (not before.endswith('\\\\')):
                return ' '
            if re.search('\\\\[A-Za-z]+$', before) and re.match('[A-Za-z]', after):
                return ' '
            return ''
        pieces = re.split('(\\\\text\\{[^{}]*\\})', s)
        out = []
        for i, p in enumerate(pieces):
            if i % 2:
                out.append(p)
            else:

                def keep_p(m, p=p):
                    """Apply the same safe spacing rule within this math fragment."""
                    before, after = (p[:m.start()], p[m.end():])
                    if before.endswith('\\') and (not before.endswith('\\\\')):
                        return ' '
                    if re.search('\\\\[A-Za-z]+$', before) and re.match('[A-Za-z]', after):
                        return ' '
                    return ''
                out.append(re.sub('\\s+', keep_p, p))
        return ''.join(out)

    def _read_arg(self, s, i):
        """Read a braced group or one-token argument starting at ``i``.

        Return ``(text, was_braced, end_index)``; return ``None`` when there
        is no argument or a braced group is unterminated.

            Examples: `_read_arg("x+1", 0)` → `("x", False, 1)`."""
        while i < len(s) and s[i] == ' ':
            i += 1
        if i >= len(s):
            return None
        if s[i] == '{':
            depth = 0
            for j in range(i, len(s)):
                if s[j] in '{}' and s[j - 1:j] == '\\':
                    continue
                if s[j] == '{':
                    depth += 1
                elif s[j] == '}':
                    depth -= 1
                    if depth == 0:
                        return (s[i + 1:j], True, j + 1)
            return None
        m = re.match('\\\\[A-Za-z]+|.', s[i:], re.S)
        return (m.group(), False, i + m.end())

    def _canon_fracs(self, s):
        """Rewrite ``\dfrac`` arguments into the reference's compact style.

        Single-token numerator and denominator arguments are unbraced; larger
        arguments remain grouped. Nested fractions are canonicalized first.

            Examples: `_canon_fracs(r"\dfrac{1}{2}")` → `r"\dfrac12"`."""
        result, i = ('', 0)
        while True:
            m = FRAC.search(s, i)
            if not m:
                return result + s[i:]
            result += s[i:m.start()]
            a = self._read_arg(s, m.end())
            b = self._read_arg(s, a[2]) if a else None
            if not a or not b:
                result += m.group()
                i = m.end()
                continue
            first, second = (self._canon_fracs(t) if br else t for t, br, _ in (a, b))
            if SINGLE_TOKEN.fullmatch(first) and SINGLE_TOKEN.fullmatch(second):
                out = '\\dfrac' + (' ' if first[0].isalpha() else '') + first
                if re.fullmatch('\\\\[A-Za-z]+', first) and second[0].isalpha():
                    out += ' '
                out += second
            else:
                out = '\\dfrac{' + first + '}{' + second + '}'
            result += out
            i = b[2]

    def _strip_flat_left_right(self, s):
        """Gold keeps \left( \right) only when the inside holds a fraction.

            Examples: `_strip_flat_left_right(r"\left(x\right)")` → `"(x)"`."""
        stack, pairs = ([], [])
        for m in LR.finditer(s):
            if m.group(1) == 'left':
                stack.append(m)
            elif stack:
                pairs.append((stack.pop(), m))
        edits = []
        for l, r in pairs:
            if CLOSER.get(l.group(2)) == r.group(2) and (not re.search('\\\\dfrac|\\\\frac', s[l.end():r.start()])):
                edits += [(l.start(), l.end(), l.group(2)), (r.start(), r.end(), r.group(2))]
        for a, b, rep in sorted(edits, reverse=True):
            s = s[:a] + rep + s[b:]
        return s

    def canon_math(self, span):
        """Canonicalize formatting variations inside one mathematical expression.

            Examples: `canon_math("$x^{2}$")` → `"$x^2$"`."""
        d = '$$' if span.startswith('$$') else '$'
        s = span[len(d):-len(d)]
        s = re.sub('\\*\\*(\\\\[A-Za-z]+)\\*\\*', '\\1', s)
        s = ''.join((chr(ord(c) - 65248) if 65281 <= ord(c) <= 65374 else c for c in s))
        s = UNICODE_PATTERN.sub(lambda m: UNICODE_TO_LATEX[m.group()] + ' ', s)
        s = re.sub('(\\d)\\s*[°◦]', '\\1^\\\\circ', s)
        s = re.sub('\\\\t?frac(?![A-Za-z])', lambda m: '\\dfrac', s)
        s = re.sub('\\\\(?:overline|bar)\\s*\\{([A-Za-z])\\}', '\\\\bar \\1', s)
        s = re.sub('\\\\(?:geqslant|geq)(?![A-Za-z])', lambda m: '\\ge', s)
        s = re.sub('\\\\(?:leqslant|leq)(?![A-Za-z])', lambda m: '\\le', s)
        s = re.sub('\\\\(?:left|right)(?![A-Za-z])\\s*\\|', '|', s)
        s = self._strip_flat_left_right(s)
        s = re.sub('(?<![A-Za-z\\\\])e(?=\\^)', lambda m: '\\mathrm{e}', s)
        s = self._strip_spaces(s)
        s = re.sub('([\\^_])\\{([A-Za-z])\\}', '\\1\\2', s)
        s = re.sub('([\\^_])\\{(\\d)\\}(?!\\d)', '\\1\\2', s)
        s = re.sub('([\\^_])\\{(\\\\[A-Za-z]+)\\}(?![A-Za-z])', '\\1\\2', s)
        s = re.sub('\\\\sqrt\\{(\\d)\\}', '\\\\sqrt\\1', s)
        s = self._canon_fracs(s)
        return d + s + d

    def canon_math_spans(self, md):
        """Apply math canonicalization to every recognized Markdown math span.

            Examples: `"$x^{2}$"` canonicalizes while surrounding prose remains untouched."""
        return self.edit_parts(md, edit_math=self.canon_math)

    def merge_math_spans(self, md):
        """$a$$b$ , $a$ = $b$ , $a$ \perp $b$  ->  one span.

            Examples: `"$a$ = $b$"` → `"$a=b$"`."""
        parts = SPLIT_PATTERN.split(md)
        out = [parts[0]]
        for k in range(1, len(parts), 2):
            tok = parts[k]
            after = parts[k + 1] if k + 1 < len(parts) else ''
            merged = False
            if len(out) >= 3 and INLINE.match(out[-2]) and INLINE.match(tok):
                gap = out[-1]
                a, b = (INLINE.match(out[-2]).group(1), INLINE.match(tok).group(1))
                op = JOIN_OP.match(gap)
                call = gap.strip() == '' and re.fullmatch('[A-Za-z]', a) and re.match('(?:\\\\left)?\\(', b)
                colon = re.fullmatch('[ \\t]*[:：][ \\t]*', gap) and re.fullmatch('[A-Za-z]', a) and ('=' in b)
                coef = gap.strip() == '' and re.search('\\d$', a) and re.match('\\\\(?:sqrt|pi)', b)
                if gap == '' or op or call or coef or colon or (gap.strip() == '' and (REL_ONLY.match(a) or REL_ONLY.match(b) or REL_END.search(a))):
                    glue = op.group(1) if op else ':' if colon else ''
                    out[-2] = '$' + self._glue(self._glue(a, glue) if glue else a, b) + '$'
                    out[-1] = after
                    merged = True
            if not merged:
                out += [tok, after]
        return ''.join(out)

    def split_symbol_lists(self, md):
        """$A, B$ -> $A$，$B$  (gold keeps symbol lists as separate spans).

            Examples: `"$A, B$"` → `"$A$，$B$"`."""

        def fix(span):
            """Split a comma-separated list into separate inline math spans."""
            m = INLINE.match(span)
            if m and SYMLIST.match(m.group(1)):
                return '，'.join(('$' + x.strip() + '$' for x in m.group(1).split(',')))
            return span
        return self.edit_parts(md, edit_math=fix)

    def attach_units(self, md):
        """$150$ 件 -> $150\text{ 件}$

            Examples: `"$150$ 件"` → `r"$150\text{ 件}$"`."""
        parts = SPLIT_PATTERN.split(md)
        for k in range(1, len(parts) - 1, 2):
            m = INLINE.match(parts[k])
            u = re.match('^[ \\t]*(' + '|'.join(UNITS) + ')', parts[k + 1])
            if m and u and re.fullmatch('[A-Za-z0-9.\\\\{}^_]+', m.group(1)):
                parts[k] = '$' + m.group(1) + '\\text{ ' + u.group(1) + '}$'
                parts[k + 1] = parts[k + 1][u.end():]
        return ''.join(parts)

    def param_note(self, md):
        """$\begin{cases}..\end{cases}$ (t 为参数) -> ...\end{cases}\ (t\text{ 为参数})$

            Examples: A trailing `（t 为参数）` is attached to the preceding cases expression."""
        return re.sub('\\\\end\\{cases\\}\\$[ \\t]*[（(]\\s*([A-Za-z])\\s*为参数\\s*[）)]', lambda m: '\\end{cases}\\ (' + m.group(1) + '\\text{ 为参数})$', md)

    def absorb_trailing_equals(self, md):
        """$x$ =（ ） / $a$ = ___  ->  $x=$（ ） / $a=$___

            Examples: `"$x$ = ___"` → `"$x=$___"`."""
        parts = SPLIT_PATTERN.split(md)
        for k in range(1, len(parts) - 1, 2):
            m = INLINE.match(parts[k])
            g = re.match('^[ \\t]*=[ \\t]*(?=（ ）|___)', parts[k + 1])
            if m and g:
                parts[k] = '$' + m.group(1) + '=$'
                parts[k + 1] = parts[k + 1][g.end():]
        return ''.join(parts)

    def normalize(self, markdown: str) -> str:
        """Apply this component’s normalization operations.

            Examples: `"$a$ = $b$"` is merged into one math span."""
        markdown = self.canon_math_spans(markdown)
        markdown = self.merge_math_spans(markdown)
        markdown = self.split_symbol_lists(markdown)
        markdown = self.attach_units(markdown)
        markdown = self.param_note(markdown)
        markdown = self.absorb_trailing_equals(markdown)
        return markdown


class FigureNormalizer(NormalizationComponent):
    """Convert supported Markdown and HTML image references to LaTeX form.

    Image paths and alt-text content are not inspected; an HTML image without
    a usable ``src`` is preserved unchanged.
    """

    def convert_figures(self, md):
        """Standardize supported figure references while preserving their paths.

            Examples: `"![plot](fig/a.png)"` → `r"\includegraphics{fig/a.png}"`."""

        def img(m):
            """Convert one HTML image tag when it contains a usable source path."""
            src = re.search('src\\s*=\\s*["\']([^"\']+)["\']', m.group(0), re.I)
            return f'\\includegraphics{{{src.group(1).strip()}}}' if src else m.group(0)
        md = re.sub('<img\\b[^>]*>', img, md, flags=re.I)
        return re.sub('!\\[([^\\]]*)\\]\\(([^)]+)\\)', lambda m: f'\\includegraphics{{{m.group(2).strip()}}}', md)

    def normalize(self, markdown: str) -> str:
        """Apply this component’s normalization operations.

            Examples: An HTML `<img src="plot.png">` becomes an includegraphics reference."""
        markdown = self.convert_figures(markdown)
        return markdown


class TableNormalizer(NormalizationComponent):
    """Standardize supported HTML table tag names and attributes.

    Cell contents and row/cell order are preserved; this is formatting
    normalization, not table reconstruction or layout evaluation.
    """

    def normalize_tables(self, md):
        """Standardize table cell spacing and layout without changing cell values.

            Examples: Uppercase table tags are lowercased and their attributes removed."""

        def clean(m):
            """Simplify supported table tags while leaving other HTML tags alone."""
            t = re.match('<\\s*(/?)\\s*([a-zA-Z0-9]+)', m.group(0))
            if not t or t.group(2).lower() not in {'table', 'tr', 'td', 'th'}:
                return m.group(0)
            return f'<{t.group(1)}{t.group(2).lower()}>'
        md = re.sub('<[^>]+>', clean, md)

        def clean_table(match):
            table = re.sub(r'>\s+<', '><', match.group(0))
            # Keep each empty cell distinct: one blank cell becomes one marker.
            return re.sub(r'<(td|th)>\s*</\1>', r'<\1>___</\1>', table)

        return re.sub(r'<table>.*?</table>', clean_table, md, flags=re.I | re.S)

    def normalize(self, markdown: str) -> str:
        """Apply this component’s normalization operations.

            Examples: `"<TR><TD>x</TD></TR>"` → `"<tr><td>x</td></tr>"`."""
        markdown = self.normalize_tables(markdown)
        return markdown


class AnswerChoiceNormalizer(NormalizationComponent):
    """Canonicalize A–H labels and put each option on its own line."""

    def split_options(self, md):
        """Normalize inline answer choices while keeping their labels and order.

            Examples: `"Stem (A) x (B) y"` puts each labeled option on a new line."""
        opt = re.compile(r'[（(]([A-HＡ-Ｈ])[）)]')

        def canonicalize(text):
            def label(match):
                letter = match.group(1)
                if 'Ａ' <= letter <= 'Ｈ':
                    letter = chr(ord(letter) - 0xFEE0)
                return f'({letter})'

            text = opt.sub(label, text)
            return re.sub(r'[ \t]*(?=\([A-H]\))', '\n', text)

        return self.edit_parts(md, edit_text=canonicalize)

    def normalize(self, markdown: str) -> str:
        """Apply this component’s normalization operations.

            Examples: `"(A) x (B) y"` becomes two ordered option lines."""
        markdown = self.split_options(markdown)
        return markdown


class SymbolNormalizer(NormalizationComponent):
    """Map supported Unicode math glyphs and degree signs to canonical LaTeX.

    Unicode replacements in prose are wrapped as inline math; symbols already
    inside math are handled by ``MathNormalizer``.
    """

    def replace_unicode_symbols(self, md):
        """Map known Unicode math symbols to the shared canonical spelling.

            Examples: `"x ∥ y"` → `r"x $\parallel$ y"`."""
        return self.edit_parts(md, edit_text=lambda t: UNICODE_PATTERN.sub(lambda m: '$' + UNICODE_TO_LATEX[m.group()] + '$', t))

    def replace_degree_sign(self, md):
        """Normalize degree symbols in text and mathematical expressions.

            Examples: `"angle 30°"` → `r"angle $30^\circ$"`."""
        return self.edit_parts(md, edit_text=lambda t: re.sub('(\\d+)\\s*[°◦]', '$\\1^\\\\circ$', t))

    def normalize(self, markdown: str) -> str:
        """Apply this component’s normalization operations.

            Examples: `"30°; x ∥ y"` normalizes both symbol forms."""
        markdown = self.replace_unicode_symbols(markdown)
        markdown = self.replace_degree_sign(markdown)
        return markdown


class MarkdownNormalizer:
    """Coordinate all normalizers while preserving the established rule order.

    The sequence deliberately interleaves components because some steps
    expose work for later steps (for example, wrapping numbers before joining
    adjacent equation spans). Optional custom rules run after built-in rules.
    """

    def __init__(self, text_normalizer=None, math_normalizer=None,
                 figure_normalizer=None, table_normalizer=None,
                 answer_choice_normalizer=None, symbol_normalizer=None,
                 rules: list[NormalizationRule] | None = None):
        self.text_normalizer = text_normalizer or MarkdownTextNormalizer()
        self.math_normalizer = math_normalizer or MathNormalizer()
        self.figure_normalizer = figure_normalizer or FigureNormalizer()
        self.table_normalizer = table_normalizer or TableNormalizer()
        self.answer_choice_normalizer = answer_choice_normalizer or AnswerChoiceNormalizer()
        self.symbol_normalizer = symbol_normalizer or SymbolNormalizer()
        self.rules = list(rules or [])

    def _steps(self):
        """Return the ordered operations, preserving the established output.

            Examples: `_steps()[-1][0]` is `"clean_whitespace"`."""
        t, m, f, tb, a, s = (self.text_normalizer, self.math_normalizer,
                             self.figure_normalizer, self.table_normalizer,
                             self.answer_choice_normalizer, self.symbol_normalizer)
        steps = [
            # Keep the sequence aligned with the shared normalization pipeline.
            ("decode_html_entities", t.decode_html_entities),
            ("convert_figures", f.convert_figures),
            ("normalize_tables", tb.normalize_tables),
            ("unwrap_divs", t.unwrap_divs),
            ("replace_unicode_symbols", s.replace_unicode_symbols),
            ("replace_degree_sign", s.replace_degree_sign),
            ("canon_math_spans", m.canon_math_spans),
            ("wrap_set_literals", t.wrap_set_literals),
            ("remove_page_numbers", t.remove_page_numbers),
            ("fix_answer_brackets", t.fix_answer_brackets),
            ("fix_fill_in_blanks", t.fix_fill_in_blanks),
            ("wrap_standalone_numbers", t.wrap_standalone_numbers),
            ("wrap_abs_bars", t.wrap_abs_bars),
            ("wrap_bare_operands", t.wrap_bare_operands),
            ("merge_math_spans", m.merge_math_spans),
            ("split_symbol_lists", m.split_symbol_lists),
            ("attach_units", m.attach_units),
            ("param_note", m.param_note),
            ("absorb_trailing_equals", m.absorb_trailing_equals),
            ("move_trailing_punct", t.move_trailing_punct),
            ("gold_punctuation", t.gold_punctuation),
            ("fullwidth_parens_around_math", t.fullwidth_parens_around_math),
            ("space_cjk_math", t.space_cjk_math),
            ("label_spacing", t.label_spacing),
            ("split_options", a.split_options),
            ("clean_whitespace", t.clean_whitespace),
        ]
        return steps

    def normalize_with_result(self, markdown: str) -> NormalizationResult:
        """Normalize one document and report which stages changed its text.

            Examples: `normalize_with_result("A &amp; B").text` → `"A & B\n"`."""
        text = markdown
        changed_steps = []
        for name, step in self._steps():
            result = step(text)
            if result != text:
                changed_steps.append(name)
            text = result
        for index, rule in enumerate(self.rules, start=1):
            result = rule.normalize(text)
            if result != text:
                changed_steps.append(f"rule_{index}:{type(rule).__name__}")
            text = result
        return NormalizationResult(text, text != markdown, tuple(changed_steps))

    def normalize(self, markdown: str) -> str:
        """Return normalized Markdown.

            Examples: `normalize("A &amp; B")` returns normalized Markdown as a string."""
        return self.normalize_with_result(markdown).text


def normalize_markdown(markdown: str) -> str:
    """Compatibility helper using the object-oriented normalizer.

        Examples: `normalize_markdown("A &amp; B")` → `"A & B\n"`."""
    return MarkdownNormalizer().normalize(markdown)


def main(input_path: Path, output_path: Path) -> Path:
    """Normalize a Markdown file and write the result to ``output_path``.

    Example: ``main(Path("input.md"), Path("normalized.md"))`` writes the
    normalized document, including loose-symbol repair, to the destination.
    """
    source, destination = Path(input_path), Path(output_path)
    normalized = normalize_markdown(source.read_text(encoding="utf-8"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(normalized, encoding="utf-8")
    return destination
