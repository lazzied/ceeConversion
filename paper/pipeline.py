# the latex goes to latex to markdown then normalize markdown
# the markdown goes to normalize markdown
import json
from pathlib import Path
from paper.evaluation.comparison.structure_comparison import StructureComparisonInput, _read_index, compare_structure
from paper.evaluation.comparison.unit_comparison import AlignmentReportWriter, run_token_alignment
from paper.evaluation.metrics.cer_evaluation import CerEvaluator, build_cjk_evaluation_input
from paper.evaluation.metrics.math_evaluation import MathEvaluator
from paper.evaluation.metrics.structure_evaluation import (
    AlignmentMetrics,
    StructuralMetrics,
    build_structure_evaluation_input,
)
from paper.utility.helper import ExamSerializer
from paper.latex_to_markdown import convert_tex
from paper.normalize_markdown import normalize_markdown
from paper.segmentation import ExamMarkdownParser
from paper.unit_extraction import UnitExtractor, unit_lookup
from paper.unit_matching import align_documents 
from paper.evaluation.summary_report import SummaryReport
from paper.error_detection.sample_preparation import TrainingSamplePreparer

gold_path= "paper/input/national_paper_a_liberal.tex"
ocr_path= "paper/input/exam.md"

#
def convert_to_markdown(input_path: Path, output_path: Path, keep_solutions: bool = False) -> Path:
    """Convert a TeX file and write the resulting Markdown document.

    Example: ``main(Path("exam.tex"), Path("exam.md"))`` writes the
    converted document and returns the destination path.
    """
    source_path, destination = Path(input_path), Path(output_path)
    converted = convert_tex(source_path.read_text(encoding="utf-8"), keep_solutions=keep_solutions)
    
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(converted, encoding="utf-8")
    
    return destination

def normalize_md(input_path: Path, output_path: Path) -> Path:
    """Normalize a Markdown file and write the result to ``output_path``.

    Example: ``main(Path("input.md"), Path("normalized.md"))`` writes the
    normalized document, including loose-symbol repair, to the destination.
    """
    source, destination = Path(input_path), Path(output_path)
    normalized = normalize_markdown(source.read_text(encoding="utf-8"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(normalized, encoding="utf-8")
    return destination


def segment(input_path: Path, output_path: Path) -> Path:
    """Segment a Markdown file and save its exam structure as JSON.
    Example: ``main(Path("exam.md"), Path("exam_segmentation.json"))``.
    """
    source, destination = Path(input_path), Path(output_path)

    markdown = source.read_text(encoding="utf-8")
    exam = ExamMarkdownParser().parse(markdown)
    ExamSerializer().write(exam, destination)
    return destination

def extract_units(input_path: Path, output_path: Path) -> Path:
    """Extract units from a segmentation JSON file and save them as JSON."""
    source, destination = Path(input_path), Path(output_path)
    document = json.loads(source.read_text(encoding="utf-8"))
    units = UnitExtractor().extract(document).to_dict()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(units, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return destination

def align_units(ocr_path: Path, gold_path: Path, output_path: Path,
         *, min_similarity: float = 0.35) -> Path:
    """Align two extracted unit-index JSON files and save the results as JSON."""
    ocr_source, gold_source, destination = map(Path, (ocr_path, gold_path, output_path))
    ocr_document = json.loads(ocr_source.read_text(encoding="utf-8"))
    gold_document = json.loads(gold_source.read_text(encoding="utf-8"))
    rows = align_documents(ocr_document, gold_document, min_similarity=min_similarity)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return destination


def compare_units(input_path: Path, output_path: Path) -> Path:
    """Read matched-unit rows, compare their content, and write a JSON report."""
    source, destination = Path(input_path), Path(output_path)
    rows = json.loads(source.read_text(encoding="utf-8"))
    report = run_token_alignment(rows)
    AlignmentReportWriter().write_report(destination, report)
    return destination

def compare_struct(ocr_index_path: Path, gold_index_path: Path, alignment_path: Path,
         output_path: Path) -> Path:
    """Compare extracted indexes using saved unit matches and write findings."""
    rows = json.loads(Path(alignment_path).read_text(encoding="utf-8"))
    report = compare_structure(StructureComparisonInput(
        _read_index(ocr_index_path), _read_index(gold_index_path), rows,
    ))
    destination = Path(output_path)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination

def evaluate_structure(input_path, output_path):
    source, destination = Path(input_path), Path(output_path)
    data = json.loads(source.read_text(encoding="utf-8"))
    rows = data["rows"]
    ocr_units = data.get("ocr_units") or (
        unit_lookup(data["ocr_document"]) if data.get("ocr_document") is not None else {}
    )
    reference_units = data.get("reference_units") or (
        unit_lookup(data["reference_document"])
        if data.get("reference_document") is not None else {}
    )
    alignment = AlignmentMetrics()
    reading_order = data.get("reading_order")
    if reading_order is None and data.get("reference_document") is not None:
        reading_order = alignment.reading_order(rows, data["reference_document"])
    reading_order = reading_order or {"accuracy_proxy": None}
    report = {
        "unit_level": alignment.coverage(rows),
        "reading_order": reading_order,
        "excluded_fraction": alignment.excluded_fraction(rows),
        "structural_metrics": StructuralMetrics(alignment).evaluate(
            rows,
            ocr_units,
            reference_units,
            reading_order,
            structure_report=data.get("structure_report"),
            math_report=data.get("math_report"),
            taxonomy_report=data.get("taxonomy_report"),
            document_name=data.get("document_name", "document"),
        ),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination
    
def evaluate_math(input_path, output_path):
    source, destination = Path(input_path), Path(output_path)
    data = json.loads(source.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else data["rows"]
    variant = "raw" if isinstance(data, list) else data.get("variant", "raw")
    report = MathEvaluator().evaluate(rows, variant=variant)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination
    
def evaluate_cjk(input_path, output_path):
    source, destination = Path(input_path), Path(output_path)
    data = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(data, list):
        rows, ocr_units, reference_units = data, None, None
    else:
        rows = data["rows"]
        ocr_units = data.get("ocr_units")
        reference_units = data.get("reference_units")
    report = CerEvaluator().evaluate(rows, ocr_units, reference_units)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination

def organize_output_directories(output_dir: Path) -> dict:
    """Create and return the folder layout used by the pipeline stages."""
    root = Path(output_dir)
    layout = {
        "raw": root / "1_raw",
        "normalized": root / "2_normalized",
        "alignment": root / "3_alignment",
        "evaluation": root / "4_evaluation",
        "error_detection": root / "5_error_detection",
    }

    for directory in layout.values():
        directory.mkdir(parents=True, exist_ok=True)

    layout["structure_evaluation"] = layout["evaluation"] / "structure"
    layout["math_evaluation"] = layout["evaluation"] / "math"
    layout["cjk_evaluation"] = layout["evaluation"] / "cjk"
    for directory in (
        layout["structure_evaluation"],
        layout["math_evaluation"],
        layout["cjk_evaluation"],
        layout["error_detection"],
    ):
        directory.mkdir(parents=True, exist_ok=True)

    return layout


## OCR-vs-reference pipeline

def run_pipeline(*, gold_input=gold_path, ocr_input=ocr_path,
                 output_dir="paper/output") -> dict:
    """Run the complete raw and normalized Markdown evaluation pipeline."""
    folders = organize_output_directories(output_dir)
    raw = folders["raw"]
    normalized = folders["normalized"]
    alignment = folders["alignment"]

    # ocr raw
    #ocr_raw_md = convert_to_markdown
    segment(ocr_input, raw / "ocr_segmentation.json")
    extract_units(raw / "ocr_segmentation.json", raw / "ocr_units.json")

    # gold raw
    gold_raw_md = convert_to_markdown(gold_input, raw / "gold.md")
    segment(gold_raw_md, raw / "gold_segmentation.json")
    extract_units(raw / "gold_segmentation.json", raw / "gold_units.json")

    gold_normalized_md = normalize_md(raw / "gold.md", normalized / "gold.md")
    segment(gold_normalized_md, normalized / "gold_segmentation.json")
    extract_units(normalized / "gold_segmentation.json", normalized / "gold_units.json")

    ocr_normalized_md = normalize_md(ocr_input, normalized / "ocr.md")
    segment(ocr_normalized_md, normalized / "ocr_segmentation.json")
    extract_units(normalized / "ocr_segmentation.json", normalized / "ocr_units.json")

    align_units(normalized / "ocr_units.json",
                normalized / "gold_units.json",
                alignment / "unit_alignment.json")
    compare_units(alignment / "unit_alignment.json",
                  alignment / "unit_report.json")
    compare_struct(normalized / "ocr_units.json",
                   normalized / "gold_units.json",
                   alignment / "unit_alignment.json",
                   alignment / "structure_report.json")

    training_samples = TrainingSamplePreparer().prepare(
        alignment / "unit_report.json",
        alignment / "structure_report.json",
        folders["error_detection"] / "training_samples.jsonl",
    )

    structure_folder = folders["structure_evaluation"]
    build_structure_evaluation_input(
        normalized / "ocr_segmentation.json",
        normalized / "gold_segmentation.json",
        alignment / "unit_alignment.json",
        alignment / "structure_report.json",
        structure_folder / "evaluation_input.json",
    )
    evaluate_structure(structure_folder / "evaluation_input.json",
                       structure_folder / "evaluation_report.json")

    math_folder = folders["math_evaluation"]
    evaluate_math(alignment / "unit_alignment.json",
                  math_folder / "evaluation_report.json")

    cjk_folder = folders["cjk_evaluation"]
    build_cjk_evaluation_input(
        normalized / "ocr_segmentation.json",
        normalized / "gold_segmentation.json",
        alignment / "unit_alignment.json",
        cjk_folder / "evaluation_input.json",
    )
    evaluate_cjk(cjk_folder / "evaluation_input.json",
                 cjk_folder / "evaluation_report.json")

    summary_report = SummaryReport(
        structure_folder / "evaluation_report.json",
        math_folder / "evaluation_report.json",
        cjk_folder / "evaluation_report.json",
    ).write(folders["evaluation"] / "summary_report.json")

    return {
        "alignment": alignment / "unit_alignment.json",
        "unit_report": alignment / "unit_report.json",
        "structure_report": alignment / "structure_report.json",
        "structure_evaluation": structure_folder / "evaluation_report.json",
        "math_evaluation": math_folder / "evaluation_report.json",
        "cjk_evaluation": cjk_folder / "evaluation_report.json",
        "summary_report": summary_report,
        "training_samples": training_samples,
    }


def main() -> dict:
    """Run the pipeline using the module defaults."""
    return run_pipeline()


if __name__ == "__main__":
    main()

