import json
import tempfile
import unittest
from pathlib import Path

from paper.error_detection.sample_preparation import TrainingSamplePreparer
from paper.evaluation.comparison.unit_comparison import run_token_alignment
from paper.evaluation.metrics.math_evaluation import MathEvaluator
from paper.unit_matching import BlockSimilarity, align_documents


def _unit(unit_id, unit_type, text, **extra):
    return {"unit_id": unit_id, "unit_type": unit_type, "text": text, **extra}


class TrainingPipelineTests(unittest.TestCase):
    def test_inline_equations_get_stable_alignment_pairs(self):
        ocr = {
            "questions": [_unit("o.q1", "question", "Let $x=1$.")],
            "groups": {"o.q1": {
                "question": _unit("o.q1", "question", "Let $x=1$.", number=1),
                "sub_questions": [], "equations": [
                    _unit("o.q1.eq1", "inline_equation", "x=1", parent_unit_id="o.q1",
                          parent_subquestion_id=None, location="stem"),
                ], "display_equations": [], "content_units": [],
            }},
        }
        gold = {
            "questions": [_unit("g.q1", "question", "Let $x=2$.")],
            "groups": {"g.q1": {
                "question": _unit("g.q1", "question", "Let $x=2$.", number=1),
                "sub_questions": [], "equations": [
                    _unit("g.q1.eq1", "inline_equation", "x=2", parent_unit_id="g.q1",
                          parent_subquestion_id=None, location="stem"),
                ], "display_equations": [], "content_units": [],
            }},
        }
        rows = align_documents(ocr, gold)
        equation_rows = [row for row in rows if row["unit_type"] == "inline_equation"]
        self.assertEqual(len(equation_rows), 1)
        self.assertEqual(equation_rows[0]["ocr_unit_id"], "o.q1.eq1")
        self.assertEqual(equation_rows[0]["gold_unit_id"], "g.q1.eq1")
        self.assertFalse(equation_rows[0]["count_in_metrics"])

    def test_equation_edits_are_not_repeated_as_token_candidates(self):
        report = run_token_alignment([{
            "unit_type": "inline_equation", "ocr_unit_id": "o.eq1",
            "gold_unit_id": "g.eq1", "operation": "match", "match_method": "question_scope",
            "comparison_method": "exact", "similarity": 0.5, "excluded": False,
            "ocr_text": "x=2", "gold_text": "x=1",
        }])
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["unit_alignments"][0]["token_errors"], [])

    def test_math_report_uses_equation_ids_and_does_not_recount_parent_text(self):
        rows = [
            {
                "unit_type": "question", "ocr_unit_id": "o.q1", "gold_unit_id": "g.q1",
                "ocr_text": "Value $x=2$.", "gold_text": "Value $x=1$.",
            },
            {
                "unit_type": "inline_equation", "ocr_unit_id": "o.q1.eq1",
                "gold_unit_id": "g.q1.eq1", "ocr_parent_id": "o.q1",
                "gold_parent_id": "g.q1", "ocr_text": "x=2", "gold_text": "x=1",
            },
        ]
        report = MathEvaluator().evaluate(rows, variant="test")
        self.assertEqual(len(report["equations"]), 1)
        self.assertEqual(report["equations"][0]["ocr_unit_id"], "o.q1.eq1")
        self.assertEqual(report["equations"][0]["gold_unit_id"], "g.q1.eq1")

    def test_figure_paths_do_not_define_identity(self):
        score = BlockSimilarity().score(
            _unit("o.fig", "figure", "ocr/path.png", location="block[2]"),
            _unit("g.fig", "figure", "gold/path.png", location="block[2]"),
        )
        self.assertEqual(score, 1.0)

    def test_clean_and_error_samples_share_full_span_schema(self):
        report = {"unit_alignments": [
            {
                "unit_type": "question", "operation": "match", "similarity": 1.0,
                "ocr_unit_id": "o.q1", "gold_unit_id": "g.q1",
                "ocr_text": "Same sentence.", "gold_text": "Same sentence.",
                "token_errors": [], "excluded": False,
            },
            {
                "unit_type": "question", "operation": "match", "similarity": 0.8,
                "ocr_unit_id": "o.q2", "gold_unit_id": "g.q2",
                "ocr_text": "若 a-2b 与 c 共线，则 x=（ ）",
                "gold_text": r"若 $\boldsymbol{a}-2\boldsymbol{b}$ 与 $\boldsymbol{c}$ 共线，则 $x=$（ ）",
                "token_errors": [{"operation": "deletion"}], "excluded": False,
            },
            {
                "unit_type": "inline_equation", "operation": "ocr_only",
                "ocr_unit_id": "o.q2.eq1", "gold_unit_id": None,
                "ocr_text": "x=2", "gold_text": None,
            },
        ]}
        structure = {"questions": [{"errors": [{"type": "noise"}]}]}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "samples.jsonl"
            TrainingSamplePreparer().prepare(report, structure, path)
            samples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(len(samples), 2)
        for sample in samples:
            self.assertTrue({"input", "target", "labels", "review_status"}.issubset(sample))
            self.assertIsInstance(sample["input"], str)
            self.assertIsInstance(sample["target"], str)
            self.assertEqual(sample["labels"], [])
            self.assertEqual(sample["review_status"], "pending")
        self.assertEqual(samples[1]["input"], "若 a-2b 与 c 共线，则 x=（ ）")
        self.assertIn(r"\boldsymbol", samples[1]["target"])

    def test_empty_fragments_tables_and_uncertain_sentences_are_separated(self):
        report = {"unit_alignments": [
            {
                "unit_type": "question", "operation": "gold_only", "similarity": 0.0,
                "ocr_unit_id": None, "gold_unit_id": "g.q1", "ocr_text": None,
                "gold_text": "missing OCR sentence", "excluded": True,
            },
            {
                "unit_type": "choice", "operation": "match", "similarity": 1.0,
                "ocr_unit_id": "o.choice", "gold_unit_id": "g.choice",
                "ocr_text": "$2$", "gold_text": "$2$", "excluded": False,
            },
            {
                "unit_type": "table_cell", "operation": "gold_only", "similarity": 0.0,
                "ocr_unit_id": None, "gold_unit_id": "g.cell", "ocr_text": None,
                "gold_text": "___", "excluded": True,
            },
            {
                "unit_type": "text", "operation": "match", "similarity": 0.9,
                "ocr_unit_id": "o.text", "gold_unit_id": "g.text",
                "ocr_text": "First sentence. Second sentence.",
                "gold_text": "One sentence.", "excluded": False,
            },
        ]}
        structure = {"questions": [{"ocr_question_number": 1,
                                     "reference_question_number": 1,
                                     "errors": [{"type": "table_missing_in_ocr"}]}]}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "training_samples.jsonl"
            TrainingSamplePreparer().prepare(report, structure, path)
            read = lambda name: [json.loads(line) for line in (Path(temp) / name).read_text().splitlines()]
            self.assertEqual(read("training_samples.jsonl"), [])
            self.assertEqual(len(read("questionable_alignments.jsonl")), 2)
            self.assertEqual(len(read("fragment_candidates.jsonl")), 1)
            self.assertEqual(len(read("table_candidates.jsonl")), 1)
            self.assertEqual(len(read("structure_candidates.jsonl")), 1)


if __name__ == "__main__":
    unittest.main()
