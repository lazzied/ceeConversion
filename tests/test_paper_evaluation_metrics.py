from paper.evaluation_metrics import (
    _alignment_coverage,
    _evaluate_pairs,
    _manual_alignment_review,
    _question_accuracy,
)
from paper.math_evaluation import math_expressions, multi_level_math_evaluation


def test_math_extraction_handles_inline_and_display_without_double_counting():
    assert math_expressions(r"A $x+1$ and $$y^2$$ and \$5") == [
        {"delimiter": "$", "expression": "x+1"},
        {"delimiter": "$$", "expression": "y^2"},
    ]


def test_mme_reports_structure_semantics_and_expression_errors():
    rows = [{
        "unit_type": "question", "operation": "match",
        "gold_unit_id": "g1", "ocr_unit_id": "o1",
        "gold_text": r"Compute $x^2+2x+1$.",
        "ocr_text": r"Compute $(x+1)^2$.",
    }]
    result = multi_level_math_evaluation(rows, variant="raw")
    equation = result["equations"][0]
    assert equation["ast_exact_match"] is False
    assert equation["symbolic_equivalence"] is True
    assert equation["status"] == "matched"
    assert result["structural_comparison"]["equations_compared"] == 1


def test_mme_counts_missing_extra_and_n_a():
    rows = [{
        "unit_type": "question", "operation": "match",
        "gold_unit_id": "g1", "ocr_unit_id": "o1",
        "gold_text": r"$x+1$", "ocr_text": r"$x+1$ and $y+1$",
    }]
    result = multi_level_math_evaluation(rows, variant="normalized")
    assert result["counts"]["extra_equation"] == 1
    assert result["penalty_count"] == 1
    assert result["equations"][0]["status"] == "matched"
    missing = multi_level_math_evaluation([{
        "unit_type": "question", "operation": "match",
        "gold_unit_id": "g2", "ocr_unit_id": "o2",
        "gold_text": r"$a=3$", "ocr_text": "no formula",
    }], variant="raw")
    assert missing["counts"]["missing_equation"] == 1
    assert missing["penalty_count"] == 1
    assert multi_level_math_evaluation([], variant="raw")["status"] == "N/A"


def test_display_equations_are_scored_as_aligned_equation_units():
    rows = [{
        "unit_type": "display_equation", "operation": "match",
        "gold_unit_id": "g.eq1", "ocr_unit_id": "o.eq1",
        "gold_text": r"x^2+2x+1", "ocr_text": r"(x+1)^2",
    }]
    result = multi_level_math_evaluation(rows, variant="normalized")
    assert result["counts"]["matched"] == 1
    assert result["equations"][0]["equation_type"] == "display_equation"


def test_mme_malformed_math_is_separate_parsing_failure():
    rows = [{
        "unit_type": "question", "operation": "match",
        "gold_unit_id": "g1", "ocr_unit_id": "o1",
        "gold_text": r"$x=$", "ocr_text": r"$x=2$",
    }]
    result = multi_level_math_evaluation(rows, variant="raw")
    assert result["counts"]["parsing_failure"] == 1
    assert result["equations"][0]["status"] == "parsing_failure"


def test_mixed_script_cer_does_not_use_empty_script_denominator():
    rows = [{
        "operation": "match", "unit_type": "question",
        "gold_text": "中", "ocr_text": "中A",
    }]
    result = _evaluate_pairs(rows, None, None)
    assert result["by_content_class"]["latin_text"]["reference_characters"] == 0
    assert result["by_content_class"]["latin_text"]["cer"] is None
    assert result["overall"]["reference_characters"] == 1
    assert result["overall"]["total_errors"] == 0
    assert result["overall"]["cer"] == 0


def test_structural_precision_recall_f1_and_question_number_accuracy():
    rows = [
        {"operation": "match", "ocr_unit_id": "o1", "gold_unit_id": "g1", "unit_type": "question"},
        {"operation": "ocr_only", "ocr_unit_id": "o2", "gold_unit_id": None, "unit_type": "question"},
        {"operation": "gold_only", "ocr_unit_id": None, "gold_unit_id": "g2", "unit_type": "question"},
    ]
    score = _alignment_coverage(rows)
    assert (score["precision"], score["recall"], score["f1"]) == (0.5, 0.5, 0.5)
    questions = _question_accuracy(
        [{**rows[0], "ocr_unit_id": "o1", "gold_unit_id": "g1"}],
        {"o1": {"unit_type": "question", "number": 3}},
        {"g1": {"unit_type": "question", "number": 8}, "g2": {"unit_type": "question", "number": 9}},
    )
    assert questions["correctly_numbered_questions"] == 0
    assert questions["reference_questions"] == 2


def test_stale_audit_annotations_are_not_scored():
    result = _manual_alignment_review([{
        "alignment_review_label": "correct_match", "alignment_review_stale": True,
    }])
    assert result["reviewed_rows"] == 0
    assert result["alignment_precision"] is None
    assert result["alignment_recall"] is None
