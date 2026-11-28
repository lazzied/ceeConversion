import re

CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩"
CJK = r'\u4e00-\u9fff'
CHINESE = re.compile(f'[{CJK}]')

# Protected tokens (odd split indices). Only '$...' tokens are ever edited.
SPLIT_PATTERN = re.compile(
    r'(<table\b.*?</table>'
    r'|\\includegraphics\{[^}]*\}'
    r'|(?m:^\#{1,6}[ \t][^\n]*)'
    r'|\$\$.+?\$\$'
    r'|\$(?:(?!\n[ \t]*\n)[^$])+\$'          # inline math, may span single newlines
    r'|<[^>]+>'
    r'|!\[[^\]]*\]\([^)]*\))',
    re.S | re.I,
)
INLINE = re.compile(r'^\$(?!\$)(.*)\$$', re.S)

UNICODE_TO_LATEX = {
    '∥': r'\parallel', '⊥': r'\perp', '⩾': r'\ge', '≥': r'\ge',
    '⩽': r'\le', '≤': r'\le', '≈': r'\approx', '∈': r'\in',
    '∩': r'\cap', '∪': r'\cup',
}
UNICODE_PATTERN = re.compile('|'.join(re.escape(k) for k in UNICODE_TO_LATEX))

# Token patterns used by math canonicalization.
SINGLE_TOKEN = re.compile(r'[A-Za-z0-9]|\\[A-Za-z]+')
FRAC = re.compile(r'\\dfrac(?![A-Za-z])')
LR = re.compile(r'\\(left|right)(?![A-Za-z])\s*(.)', re.S)
CLOSER = {'(': ')', '[': ']'}

# Prose and span-joining patterns shared by the normalizer components.
OPS = r'[=<>+\-]'
REL_ONLY = re.compile(r'^\\(?:ge|le|parallel|perp|approx|in|cap|cup)$')
REL_END = re.compile(r'\\(?:ge|le|parallel|perp|approx|in|cap|cup)$')
JOIN_OP = re.compile(rf'^[ \t]*({OPS})[ \t]*$')
SYM = r'(?:[A-Za-z](?:_[A-Za-z0-9])?|\\[A-Za-z]+)'
SYMLIST = re.compile(rf'^{SYM}(?:\s*,\s*{SYM})+$')
UNITS = ('件',)

# Exam segmentation and unit-extraction patterns.
SUBQUESTION_LABEL = re.compile(r"^[（(]([0-9０-９]+|[一二三四五六七八九十]+)[)）]\s*(.*)$", re.S)
DISPLAY_MATH = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", re.S)
INLINE_MATH = re.compile(r"(?<!\\)\$(?!\$)(.+?)(?<!\\)\$", re.S)
STANDALONE_MATH = re.compile(r"^\$(?!\$)(.+)\$$", re.S)
TABLE_CELL = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.I | re.S)
TABLE_ROW = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.I | re.S)
QUESTION_NUMBER_PATTERNS = (
    re.compile(r"^\s*(?:第\s*)?([0-9０-９]+)\s*[.．、]\s*"),
    re.compile(r"^\s*第\s*([0-9０-９]+)\s*题\s*[：:]?\s*"),
)

NUMBER = re.compile(
    r'(?m)(^[ \t]*(?:\d{1,2}[.．、](?!\d)|[（(]\d{1,2}[）)]))'
    r'|(?<![A-Za-z0-9_$\\.])(?<!\d-)(-?\d+(?:\.\d+)?%?)(?![A-Za-z0-9_$])'
)

CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩"
