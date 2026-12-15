# the latex goes to latex to markdown then normalize markdown
# the markdown goes to normalize markdown
import json
from pathlib import Path
from paper_OOP.evaluation.comparison.structure_comparison import StructureComparisonInput, _read_index, compare_structure
from paper_OOP.evaluation.comparison.unit_comparison import AlignmentReportWriter, run_token_alignment
from paper_OOP.evaluation.metrics.cer_evaluation import CerEvaluator
from paper_OOP.evaluation.metrics.math_evaluation import MathEvaluator
from paper_OOP.evaluation.metrics.structure_evaluation import AlignmentMetrics, StructuralMetrics
from paper_OOP.utility.helper import ExamSerializer
from paper_OOP.latex_to_markdown import convert_tex
from paper_OOP.normalize_markdown import normalize_markdown
from paper_OOP.segmentation import ExamMarkdownParser
from paper_OOP.unit_extraction import UnitExtractor, unit_lookup
from paper_OOP.unit_matching import align_documents 

gold_path= "paper_OOP/input/national_paper_a_liberal.tex"
ocr_path= "paper_OOP/input/exam.md"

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

def build_structure_evaluation_input(ocr_document_path, reference_document_path,
                                   alignment_path, structure_report_path,
                                   output_path, *, document_name="exam"):
    """Combine alignment rows and structural findings for evaluate_structure."""
    payload = {
        "rows": json.loads(Path(alignment_path).read_text(encoding="utf-8")),
        "ocr_document": json.loads(Path(ocr_document_path).read_text(encoding="utf-8")),
        "reference_document": json.loads(Path(reference_document_path).read_text(encoding="utf-8")),
        "structure_report": json.loads(Path(structure_report_path).read_text(encoding="utf-8")),
        "document_name": document_name,
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination

def build_cjk_evaluation_input(ocr_document_path, reference_document_path,
                              alignment_path, output_path):
    """Build the rows and unit maps consumed by evaluate_cjk."""
    ocr_document = json.loads(Path(ocr_document_path).read_text(encoding="utf-8"))
    reference_document = json.loads(Path(reference_document_path).read_text(encoding="utf-8"))
    payload = {
        "rows": json.loads(Path(alignment_path).read_text(encoding="utf-8")),
        "ocr_units": unit_lookup(ocr_document),
        "reference_units": unit_lookup(reference_document),
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination


 ##type:ocr diff gold
 #edit: raw diff normalized
 #type_edit_md

##comparison of raw ocr markdown and gold markdown: run segmentation 
#raw_ocr markdown here
segment(ocr_path, "paper_OOP/output/ocr_raw_segmentation.json")
extract_units("paper_OOP/output/ocr_raw_segmentation.json", "paper_OOP/output/ocr_raw_units.json")
#converting gold to latex
gold_raw_md = convert_to_markdown(gold_path, "paper_OOP/output/gold_raw.md")
segment(gold_raw_md, "paper_OOP/output/gold_raw_segmentation.json")
extract_units("paper_OOP/output/gold_raw_segmentation.json", "paper_OOP/output/gold_raw_units.json")


# now evaluation : 

# now we apply normalization
gold_normalized_md = normalize_md("paper_OOP/output/gold_raw.md", "paper_OOP/output/gold_normalized.md")
segment(gold_normalized_md, "paper_OOP/output/gold_normalized_segmentation.json")
extract_units("paper_OOP/output/gold_normalized_segmentation.json", "paper_OOP/output/gold_normalized_units.json")
ocr_normalized_md = normalize_md(ocr_path, "paper_OOP/output/ocr_normalized.md")
segment(ocr_normalized_md, "paper_OOP/output/ocr_normalized_segmentation.json")
extract_units("paper_OOP/output/ocr_normalized_segmentation.json", "paper_OOP/output/ocr_normalized_units.json")


# now take both as inputs
align_units("paper_OOP/output/ocr_normalized_units.json", "paper_OOP/output/gold_normalized_units.json", "paper_OOP/output/normalized_unit_alignment.json")


# here starts the evaluation
compare_units("paper_OOP/output/normalized_unit_alignment.json", "paper_OOP/output/normalized_unit_report.json")

# comparison of normalized MDs, and impact of normalization in improvement
compare_struct("paper_OOP/output/ocr_normalized_segmentation.json", "paper_OOP/output/gold_normalized_segmentation.json", "paper_OOP/output/normalized_unit_alignment.json", "paper_OOP/output/normalized_structure_report.json")

build_structure_evaluation_input(
    "paper_OOP/output/ocr_normalized_segmentation.json",
    "paper_OOP/output/gold_normalized_segmentation.json",
    "paper_OOP/output/normalized_unit_alignment.json",
    "paper_OOP/output/normalized_structure_report.json",
    "paper_OOP/output/evaluation_structure_input.json",
)

evaluate_structure(
    "paper_OOP/output/evaluation_structure_input.json",
    "paper_OOP/output/evaluation_structure_report.json",
)

evaluate_math(
    "paper_OOP/output/normalized_unit_alignment.json",
    "paper_OOP/output/evaluation_math_report.json",
)

build_cjk_evaluation_input(
    "paper_OOP/output/ocr_normalized_segmentation.json",
    "paper_OOP/output/gold_normalized_segmentation.json",
    "paper_OOP/output/normalized_unit_alignment.json",
    "paper_OOP/output/evaluation_cjk_input.json",
)

evaluate_cjk(
    "paper_OOP/output/evaluation_cjk_input.json",
    "paper_OOP/output/evaluation_cjk_report.json",
)

