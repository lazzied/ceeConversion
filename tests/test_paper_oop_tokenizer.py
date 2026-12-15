from paper_OOP.utility.tokenizer import (
    CharacterTokenizer,
    ContentTokenizer,
    MathSpanExtractor,
    MediaTokenizer,
    UnitSequenceFactory,
    character_records,
    display_equations,
    tokenize_content,
)


def test_mixed_text_preserves_legacy_categories_and_whitespace_behavior():
    assert tokenize_content("中 English 12!") == [
        {"token": "中", "category": "cjk_text"},
        {"token": "English", "category": "latin_text"},
        {"token": "12", "category": "other_text"},
        {"token": "!", "category": "other_text"},
    ]


def test_math_span_extractor_supports_inline_display_and_bracket_delimiters():
    spans = MathSpanExtractor().extract(r"$x$ then $$y$$ then \[z\]")
    assert [(span.expression, span.delimiter) for span in spans] == [
        ("x", "$"), ("y", "$$"), ("z", r"\["),
    ]


def test_escaped_and_unclosed_dollars_remain_text():
    spans = MathSpanExtractor().extract(r"price \$5 and $x")
    assert spans == []
    assert tokenize_content(r"price \$5 and $x")


def test_consecutive_math_spans_are_extracted_independently():
    spans = MathSpanExtractor().extract("$a$$b$")
    assert [span.expression for span in spans] == ["a", "b"]


def test_character_tokens_exclude_whitespace_and_mark_math_content():
    records = character_records("中 A $x + 1$")
    assert all(not item["token"].isspace() for item in records)
    assert {item["category"] for item in records if item["token"] in "$x+1"} == {"math"}
    assert any(item["token"] == "中" and item["category"] == "cjk_text" for item in records)


def test_media_placeholders_and_unit_sequence_factory():
    media = MediaTokenizer()
    assert [r.to_dict() for r in media.tokenize_table()] == [{"token": "<table>", "category": "table"}]
    assert [r.to_dict() for r in media.tokenize_figure("a.png")] == [
        {"token": "<FIGURE:a.png>", "category": "figure"},
    ]
    factory = UnitSequenceFactory()
    assert factory.token_sequence({"unit_type": "table", "text": "ignored"})[0].token == "<table>"


def test_display_equation_compatibility_wrapper_and_content_tokenizer_unit():
    assert display_equations(r"before \[x+1\] after") == [
        {"text": "x+1", "start": 7, "end": 14},
    ]
    tokens = ContentTokenizer().tokenize_unit({"unit_type": "display_equation", "text": "x+1"})
    assert tokens[0].to_dict() == {"token": "$$", "category": "math_syntax"}
