import json
from pathlib import Path


class SummaryReport:
    """Build a compact standardized summary from pipeline reports."""

    def __init__(self, structure_report, math_report, cjk_report, document="exam"):
        self.document = document
        self.structure = self._read(structure_report)
        self.math = self._read(math_report)
        self.cjk = self._read(cjk_report)

    @staticmethod
    def _read(report):
        if isinstance(report, dict):
            return report
        return json.loads(Path(report).read_text(encoding="utf-8"))

    def to_dict(self):
        alignment = self.structure.get("unit_level", {})
        structural_metrics = self.structure.get("structural_metrics", {})
        math_counts = self.math.get("counts", {})
        structural_comparison = self.math.get("structural_comparison", {})
        semantic_comparison = self.math.get("semantic_comparison", {})
        textual_comparison = self.math.get("textual_comparison", {})
        text_overall = self.cjk.get("overall", {})

        return {
            "document": self.document,
            "alignment": {
                "precision": alignment.get("precision"),
                "recall": alignment.get("recall"),
                "f1": alignment.get("f1"),
                "matched_pairs": alignment.get("matched_pairs"),
                "ocr_only_units": alignment.get("ocr_only_units"),
                "reference_only_units": alignment.get("reference_only_units"),
            },
            "text": {
                "cer": text_overall.get("cer"),
                "substitutions": text_overall.get("substitutions"),
                "insertions": text_overall.get("insertions"),
                "deletions": text_overall.get("deletions"),
            },
            "math": {
                "matched": math_counts.get("matched"),
                "expression_errors": math_counts.get("expression_error"),
                "missing": math_counts.get("missing_equation"),
                "extra": math_counts.get("extra_equation"),
                "ast_exact_match_rate": structural_comparison.get("ast_exact_match_rate"),
                "symbolic_equivalence_rate": semantic_comparison.get("equivalence_rate"),
                "text_cer": textual_comparison.get("cer"),
            },
            "structure": {
                "reading_order_accuracy": structural_metrics.get("reading_order_accuracy"),
                "question_accuracy": (structural_metrics.get("question_accuracy") or {}).get("accuracy"),
                "structural_error_rate": (structural_metrics.get("structural_error_rate") or {}).get("rate"),
            },
        }

    def write(self, output_path):
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return destination



def main(structure_report_path, math_report_path, cjk_report_path,
         output_path, *, document="exam"):
    """Write a standardized summary report from three existing report files."""
    summary = SummaryReport(
        structure_report_path,
        math_report_path,
        cjk_report_path,
        document=document,
    )
    return summary.write(output_path)
