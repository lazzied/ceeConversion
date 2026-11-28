"""Raw/normalized CER, unit outcomes, character confusions, and normalization harm."""

from __future__ import annotations

from collections import Counter, defaultdict
from difflib import SequenceMatcher
try:
    from .math_evaluation import multi_level_math_evaluation, _text_script_records
except ImportError:
    from math_evaluation import multi_level_math_evaluation, _text_script_records

try:
    from .alignment_core import SIMILARITY_BACKEND
    from .content_alignment import edit_alignment
    from .unit_extraction import document_units, flatten_questions
except ImportError:
    from alignment_core import SIMILARITY_BACKEND
    from content_alignment import edit_alignment
    from unit_extraction import document_units, flatten_questions


def edit_counts(reference, hypothesis):
    """Count character substitutions, insertions, and deletions."""
    edits, distance, reference_length = edit_alignment(reference, hypothesis)
    counts = Counter(edit["operation"] for edit in edits)
    return (
        counts["substitution"], counts["deletion"], counts["insertion"],
        distance, reference_length,
    )


def _records(unit):
    """Return CER-eligible script characters from one prose unit."""
    if unit is None:
        return []
    kind, text = unit["unit_type"], str(unit.get("text", ""))
    if kind in {"figure", "table", "table_cell", "display_equation"}:
        return []
    label = str(unit.get("label") or "")
    if label and text.startswith(label):
        text = text[len(label):]
    return _text_script_records(text)


def _exact_match_metrics(rows):
    """Count exact mixed-script text matches without a word/token error rate."""
    exact_units = 0
    matched_units = 0
    for row in rows:
        if row.get("operation") != "match" or not row.get("count_in_metrics", True):
            continue
        if row.get("unit_type") in {"display_equation", "figure", "table", "table_cell"}:
            continue
        gold_text = str(row.get("gold_text") or "")
        ocr_text = str(row.get("ocr_text") or "")
        if row.get("gold_label") and gold_text.startswith(str(row["gold_label"])):
            gold_text = gold_text[len(str(row["gold_label"])):]
        if row.get("ocr_label") and ocr_text.startswith(str(row["ocr_label"])):
            ocr_text = ocr_text[len(str(row["ocr_label"])):]
        gold = _text_script_records(gold_text)
        ocr = _text_script_records(ocr_text)
        _, distance, _ = edit_alignment(gold, ocr)
        matched_units += 1
        exact_units += distance == 0
    return {
        "exact_match": {
            "exact_units": exact_units,
            "matched_units": matched_units,
            "rate": round(exact_units / matched_units, 6) if matched_units else None,
        },
    }


def _reading_order(ocr_document, gold_document, min_similarity=0.35):
    """Measure reference blocks aligned in the same relative OCR order."""
    try:
        from .unit_matching import align_documents
    except ImportError:
        from unit_matching import align_documents
    gold_questions = flatten_questions(gold_document)
    reference_block_counts = {q["_unit_id"]: len(q.get("blocks", [])) for q in gold_questions}
    aligned = align_documents(ocr_document, gold_document, min_similarity=min_similarity)
    paired_positions = defaultdict(set)
    for row in aligned:
        if row.get("operation") != "match" or row.get("excluded"):
            continue
        ocr_location, gold_location = row.get("ocr_location") or "", row.get("gold_location") or ""
        if not ocr_location.startswith("block[") or not gold_location.startswith("block["):
            continue
        try:
            ocr_index = int(ocr_location[6:ocr_location.index("]")])
            gold_index = int(gold_location[6:gold_location.index("]")])
        except (ValueError, IndexError):
            continue
        gold_unit_id = row.get("gold_unit_id") or ""
        root = ".".join(gold_unit_id.split(".")[:2])
        paired_positions[root].add((ocr_index, gold_index))

    in_order_total = 0
    reference_total = sum(reference_block_counts.values())
    questions_with_blocks = 0
    for question_id, positions in paired_positions.items():
        choices_by_ocr = defaultdict(set)
        for ocr_i, gold_i in positions:
            choices_by_ocr[ocr_i].add(gold_i)
        if choices_by_ocr:
            questions_with_blocks += 1
        # Longest increasing subsequence counts reference blocks retained in
        # the same relative order when OCR has inserted, omitted, or moved blocks.
        lengths_by_last_gold_index = {}
        for ocr_i in sorted(choices_by_ocr):
            previous = dict(lengths_by_last_gold_index)
            for gold_i in choices_by_ocr[ocr_i]:
                length = max((n for prior, n in previous.items() if prior < gold_i), default=0) + 1
                lengths_by_last_gold_index[gold_i] = max(lengths_by_last_gold_index.get(gold_i, 0), length)
        in_order_total += max(lengths_by_last_gold_index.values(), default=0)
    return {
        "method": "share of reference blocks matched to OCR blocks in the same relative order; longest increasing subsequence within each question",
        "matched_questions_with_blocks": questions_with_blocks,
        "reference_blocks": reference_total,
        "in_order_reference_blocks": in_order_total,
        "accuracy_proxy": round(in_order_total / reference_total, 6) if reference_total else None,
    }


def _alignment_coverage(rows):
    """Summarize unit-level precision, recall, and F1 across structural units."""
    eligible = [row for row in rows if row.get("unit_type") != "table_cell"]
    ocr_sides = sum(bool(row.get("ocr_unit_id")) for row in eligible)
    gold_sides = sum(bool(row.get("gold_unit_id")) for row in eligible)
    matched = sum(row.get("operation") == "match" and not row.get("excluded") for row in eligible)
    excluded_pairs = sum(row.get("operation") == "excluded_low_similarity" for row in eligible)
    unmatched = sum(row.get("operation") not in {"match", "excluded_low_similarity"} for row in eligible)
    ocr_only = sum(row.get("operation") == "ocr_only" for row in eligible)
    reference_only = sum(row.get("operation") == "gold_only" for row in eligible)
    precision = matched / ocr_sides if ocr_sides else None
    recall = matched / gold_sides if gold_sides else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    return {
        "definition": "Structural units include questions, subquestions, display equations, figures, tables, and non-cell content blocks.",
        "matched_pairs": matched,
        "unmatched_or_excluded_rows": unmatched,
        "excluded_low_similarity_pairs": excluded_pairs,
        "ocr_only_units": ocr_only,
        "reference_only_units": reference_only,
        "unmatched_row_fraction": round(unmatched / len(eligible), 6) if eligible else None,
        "ocr_units": ocr_sides,
        "reference_units": gold_sides,
        "true_positives": matched,
        "false_positives": ocr_sides - matched,
        "false_negatives": gold_sides - matched,
        "precision": round(precision, 6) if precision is not None else None,
        "recall": round(recall, 6) if recall is not None else None,
        "f1": round(f1, 6) if f1 is not None else None,
        # These established aliases equal precision, recall, and Sørensen–Dice F1.
        "ocr_coverage": round(precision, 6) if precision is not None else None,
        "reference_coverage": round(recall, 6) if recall is not None else None,
        "combined_coverage": round(f1, 6) if f1 is not None else None,
    }


def _question_accuracy(rows, ocr_units, gold_units):
    """Count reference questions whose aligned OCR question has the same number."""
    reference_questions = [unit for unit in gold_units.values() if unit.get("unit_type") == "question"]
    correct = 0
    for row in rows:
        if row.get("unit_type") != "question" or row.get("operation") not in {"match", "excluded_low_similarity"}:
            continue
        ocr = ocr_units.get(row.get("ocr_unit_id")) or {}
        gold_id = row.get("gold_unit_id")
        reference = gold_units.get(gold_id) or {}
        ocr_number = ocr.get("number")
        ref_number = reference.get("number")
        if ocr_number is not None and ocr_number == ref_number:
            correct += 1
    # Unit rows do not carry question numbers, so use the unit lookup metadata.
    return {
        "correctly_numbered_questions": correct,
        "reference_questions": len(reference_questions),
        "accuracy": round(correct / len(reference_questions), 6) if reference_questions else None,
    }


def _structural_metrics(rows, ocr_units, gold_units, reading_order, structure_report=None,
                        normalized_mme=None, taxonomy_report=None, document_name="document"):
    """Combine alignment scores with structural finding and equation-presence counts."""
    coverage = _alignment_coverage(rows)
    by_type = defaultdict(Counter)
    for row in rows:
        kind = row.get("unit_type", "unknown")
        if kind in {"table_cell", "display_equation"}:
            continue
        operation = row.get("operation")
        if operation == "excluded_low_similarity":
            by_type[kind]["missing"] += 1
            by_type[kind]["extra"] += 1
        elif operation == "gold_only":
            by_type[kind]["missing"] += 1
        elif operation == "ocr_only":
            by_type[kind]["extra"] += 1

    mme_counts = (normalized_mme or {}).get("counts", {})
    equation_missing = mme_counts.get("missing_equation", 0)
    equation_extra = mme_counts.get("extra_equation", 0)
    by_type["equations"]["missing"] = equation_missing
    by_type["equations"]["extra"] = equation_extra
    block_kinds = set(by_type) - {"question", "sub_question", "table", "figure", "equations"}
    by_type["blocks"]["missing"] = sum(by_type[kind]["missing"] for kind in block_kinds)
    by_type["blocks"]["extra"] = sum(by_type[kind]["extra"] for kind in block_kinds)

    structure_errors = (structure_report or {}).get("error_counts", {})
    if structure_report:
        by_type["blocks"]["missing"] = max(
            by_type["blocks"]["missing"], structure_errors.get("block_missing_in_ocr", 0)
        )
        by_type["blocks"]["extra"] = max(
            by_type["blocks"]["extra"], structure_errors.get("extra_block_in_ocr", 0)
        )
        by_type["table"]["missing"] = max(by_type["table"]["missing"],
            structure_errors.get("table_missing_in_ocr", 0)
            + structure_errors.get("table_not_rendered", 0)
        )
        by_type["table"]["extra"] = max(by_type["table"]["extra"], structure_errors.get("unexpected_table", 0))
        by_type["figure"]["missing"] = max(by_type["figure"]["missing"],
            structure_errors.get("figure_missing_in_ocr", 0)
            + structure_errors.get("figure_missing_or_misrendered", 0)
        )
        by_type["figure"]["extra"] = max(by_type["figure"]["extra"], structure_errors.get("unexpected_figure", 0))
    error_total = sum(structure_errors.values()) + equation_missing + equation_extra
    inline_reference_equations = sum(
        record.get("equation_type") == "inline_equation"
        and record.get("status") != "extra_equation"
        for record in (normalized_mme or {}).get("equations", [])
    )
    reference_count = coverage["reference_units"] + inline_reference_equations
    question_accuracy = _question_accuracy(rows, ocr_units, gold_units)
    equation_pairs = sum(mme_counts.get(key, 0) for key in (
        "matched", "expression_error", "parsing_failure", "symbolic_comparison_failure",
    ))
    equation_precision_denominator = equation_pairs + equation_extra
    equation_recall_denominator = equation_pairs + equation_missing

    tax_doc = (taxonomy_report or {}).get("documents", {}).get(document_name, {})
    segmentation_counts = tax_doc.get("equation_segmentation_counts", {})
    merge_split_count = sum(segmentation_counts.values())
    return {
        "unit_level": coverage,
        "question_accuracy": question_accuracy,
        "reading_order_accuracy": reading_order.get("accuracy_proxy"),
        "reading_order_details": reading_order,
        "missing_extra_unit_counts": {
            kind: {"missing": values["missing"], "extra": values["extra"]}
            for kind, values in sorted(by_type.items())
        },
        "structural_findings": {
            "question_number_mismatch_count": structure_errors.get("question_number_mismatch", 0),
            "extra_block_count": structure_errors.get("extra_block_in_ocr", 0),
            "missing_block_count": structure_errors.get("block_missing_in_ocr", 0),
            "missing_table_count": structure_errors.get("table_missing_in_ocr", 0) + structure_errors.get("table_not_rendered", 0),
            "unexpected_figure_count": structure_errors.get("unexpected_figure", 0),
            "missing_figure_count": structure_errors.get("figure_missing_in_ocr", 0) + structure_errors.get("figure_missing_or_misrendered", 0),
            "missing_equation_count": equation_missing,
            "extra_equation_count": equation_extra,
            "equation_merge_split_count": merge_split_count,
            "equation_segmentation_candidate_counts": segmentation_counts,
        },
        "structural_error_rate": {
            "structural_errors": error_total,
            "reference_structural_units": reference_count,
            "rate": round(error_total / reference_count, 6) if reference_count else None,
            "definition": "Structural report findings plus missing/extra inline or display equations, divided by aligned reference structural units (table cells excluded).",
        },
        "equation_presence": {
            "matched_reference_ocr_equation_pairs": equation_pairs,
            "ocr_equations": equation_pairs + equation_extra,
            "reference_equations": equation_pairs + equation_missing,
            "precision": round(equation_pairs / equation_precision_denominator, 6) if equation_precision_denominator else None,
            "recall": round(equation_pairs / equation_recall_denominator, 6) if equation_recall_denominator else None,
        },
    }


def _manual_alignment_review(audit_rows):
    """Calculate alignment precision and recall from completed human labels."""
    reviewed = [row for row in audit_rows if row.get("alignment_review_label")
                and not row.get("alignment_review_stale")]
    counts = Counter(row.get("alignment_review_label") for row in reviewed)
    true_positive = counts["correct_match"]
    false_positive = counts["incorrect_match"]
    false_negative = counts["missed_match"]
    reviewed_matches = true_positive + false_positive
    reviewed_unmatched = false_negative + counts["no_counterpart"]
    return {
        "labels": dict(sorted(counts.items())),
        "sampled_rows": len(audit_rows),
        "reviewed_rows": sum(counts.values()),
        "stale_annotated_rows": sum(bool(row.get("alignment_review_label")) and bool(row.get("alignment_review_stale")) for row in audit_rows),
        "alignment_precision": round(true_positive / reviewed_matches, 6) if reviewed_matches else None,
        "alignment_recall": round(true_positive / (true_positive + false_negative), 6) if true_positive + false_negative else None,
        "reviewed_matched_rows": reviewed_matches,
        "reviewed_unmatched_rows": reviewed_unmatched,
        "guidance": "If both unit IDs are present, choose correct_match or incorrect_match. If only one side exists, choose missed_match when its counterpart exists elsewhere, otherwise no_counterpart. Leave unreviewed rows blank.",
    }


def _math_subtype(token):
    """Place a math token in a broad symbol group for error summaries."""
    value = str(token or "")
    greek_chars = set("αβγδεζηθικλμνξοπρστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ")
    greek_commands = {
        "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta",
        "theta", "vartheta", "iota", "kappa", "lambda", "mu", "nu", "xi", "pi",
        "varpi", "rho", "varrho", "sigma", "varsigma", "tau", "upsilon", "phi",
        "varphi", "chi", "psi", "omega", "Gamma", "Delta", "Theta", "Lambda",
        "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega",
    }
    if (value.startswith("\\") and value[1:] in greek_commands) or any(char in greek_chars for char in value):
        return "greek_letters"
    if value.isdigit():
        return "digits"
    if value in {"^", "_"}:
        return "superscript_subscript"
    if value.startswith("\\"):
        return "latex_commands"
    if value.isalpha():
        return "latin_letters"
    if value in set("+-−–×·*/÷=<>≤≥≠≈∼∝±∓"):
        return "operators"
    if value in set("{}[]()|\\$"):
        return "braces_and_delimiters"
    return "other_math"


def _error_distribution(rows):
    """Count token edits by content class, unit kind, operation, and math type."""
    by_class, by_unit, by_operation = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    confusions, math_confusions, math_subtypes = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        if row.get("operation") != "match" or not row.get("count_in_metrics", True):
            continue
        for error in row.get("token_errors", []):
            category = error.get("category") or "other_text"
            operation = error.get("operation", "unknown")
            by_class[category][operation] += 1
            by_unit[row.get("unit_type", "unknown")][operation] += 1
            by_operation[operation][category] += 1
            if category in {"math", "math_syntax"}:
                subtype = _math_subtype(error.get("gold") or error.get("ocr"))
                math_subtypes[subtype][operation] += 1
            if operation == "substitution":
                pair = (error.get("gold") or "", error.get("ocr") or "")
                confusions[category][pair] += 1
                if category in {"math", "math_syntax"}:
                    math_confusions[subtype][pair] += 1
    return {
        "by_content_class": {key: dict(value) for key, value in sorted(by_class.items())},
        "by_unit_type": {key: dict(value) for key, value in sorted(by_unit.items())},
        "by_operation": {key: dict(value) for key, value in sorted(by_operation.items())},
        "by_math_subtype": {key: dict(value) for key, value in sorted(math_subtypes.items())},
        "substitution_confusions_by_class": {
            key: [{"gold": gold, "ocr": ocr, "count": count} for (gold, ocr), count in value.most_common(50)]
            for key, value in sorted(confusions.items())
        },
        "math_substitution_confusions": {
            key: [{"gold": gold, "ocr": ocr, "count": count} for (gold, ocr), count in value.most_common(50)]
            for key, value in sorted(math_confusions.items())
        },
        "confidence": {"available": False, "reason": "PaddleOCR-VL result confidence is not currently mapped to aligned text units."},
    }


def _add_edits(totals, reference, hypothesis):
    """Add one reference/hypothesis edit alignment into aggregate CER totals."""
    edits, distance, reference_length = edit_alignment(reference, hypothesis)
    totals["reference_characters"] += reference_length
    totals["overall"]["reference_characters"] += reference_length
    for record in reference:
        category = record.get("category") or "other_text"
        totals["by_category"][category]["reference_characters"] += 1
    for edit in edits:
        operation = edit["operation"]
        category = edit.get("category") or "other_text"
        totals["by_category"][category][operation + "s"] += 1
        totals["overall"][operation + "s"] += 1
    return distance, reference_length


def _metric_result(counts):
    """Add total errors and CER to a bucket of edit counts."""
    errors = counts["substitutions"] + counts["insertions"] + counts["deletions"]
    reference_length = counts["reference_characters"]
    rate = errors / reference_length if reference_length else None
    return {
        **counts,
        "total_errors": errors,
        "cer": round(rate, 6) if rate is not None else None,
        "error_percent": round(rate * 100, 3) if rate is not None else None,
    }


def _metric_bucket():
    """Create an empty CER bucket for substitutions, insertions, and deletions."""
    return {"substitutions": 0, "insertions": 0, "deletions": 0, "reference_characters": 0}


def _empty_metric_totals():
    """Create overall and per-content-class CER accumulators."""
    return {"overall": _metric_bucket(), "by_category": defaultdict(_metric_bucket), "reference_characters": 0}


def _unit_lookup(document):
    """Index all extracted units by ID for fast access during scoring."""
    _, tree = document_units(document)
    lookup = {}
    for group in tree.values():
        for unit in [group["question"], *group["sub_questions"], *group["display_equations"], *group["content_units"]]:
            lookup[unit["unit_id"]] = unit
    return lookup


def _evaluate_pairs(rows, lookup_ocr, lookup_gold, *, count_only_metric_units=True):
    """Score eligible matched rows and return overall and class-specific CER."""
    totals = _empty_metric_totals()
    alignable = 0
    per_unit = []
    for row in rows:
        if count_only_metric_units and not row.get("count_in_metrics", True):
            continue
        if row.get("operation") != "match":
            continue
        ocr = lookup_ocr.get(row.get("ocr_unit_id")) if lookup_ocr else None
        gold = lookup_gold.get(row.get("gold_unit_id")) if lookup_gold else None
        if lookup_ocr and ocr is None or lookup_gold and gold is None:
            continue
        if not lookup_ocr:
            ocr = {"unit_type": row["unit_type"], "text": row.get("ocr_text", "")}
        if not lookup_gold:
            gold = {"unit_type": row["unit_type"], "text": row.get("gold_text", "")}
        ref_records, ocr_records = _records(gold), _records(ocr)
        _add_edits(totals, ref_records, ocr_records)
        edits, distance, reference_length = edit_alignment(ref_records, ocr_records)
        # Script classes without reference characters have no defined CER
        # denominator. Their OCR-only characters must not distort another
        # script class's aggregate rate.
        reference_by_script = Counter(record.get("category") for record in ref_records)
        valid_scripts = {name for name, count in reference_by_script.items() if count}
        scored_distance = sum(
            (edit.get("category") or "latin_text") in valid_scripts for edit in edits
        )
        scored_counts = Counter(edit["operation"] for edit in edits
                                if (edit.get("category") or "latin_text") in valid_scripts)
        per_unit.append({
            "unit_type": row["unit_type"],
            "ocr_unit_id": row.get("ocr_unit_id"),
            "gold_unit_id": row.get("gold_unit_id"),
            "reference_characters": reference_length,
            "substitutions": scored_counts["substitution"],
            "insertions": scored_counts["insertion"],
            "deletions": scored_counts["deletion"],
            "total_errors": scored_distance,
            "cer": round(scored_distance / reference_length, 6) if reference_length else None,
        })
        alignable += 1
    overall = _metric_bucket()
    for class_counts in totals["by_category"].values():
        if not class_counts["reference_characters"]:
            continue
        overall["reference_characters"] += class_counts["reference_characters"]
        for field in ("substitutions", "insertions", "deletions"):
            overall[field] += class_counts[field]
    return {
        "alignable_unit_count": alignable,
        "scope": "aligned prose units; CJK and Latin characters outside dollar-delimited math; only script classes with reference characters contribute to aggregate CER; structural labels, figures, tables, and equation units excluded",
        "overall": _metric_result(overall),
        "by_content_class": {
            category: _metric_result(counts)
            for category, counts in sorted(totals["by_category"].items())
        },
        "by_unit": per_unit,
    }


def _unit_error(row, ocr_unit, gold_unit):
    """Return edit distance, reference length, and edits for one unit pair."""
    edits, distance, reference_length = edit_alignment(_records(gold_unit), _records(ocr_unit))
    return distance, reference_length, edits


def _outcome_report(normalized_rows, raw_ocr_units, raw_gold_units):
    """Compare raw and normalized edit distances and label each unit's outcome."""
    outcomes = defaultdict(Counter)
    per_unit = []
    for row in normalized_rows:
        if not row.get("count_in_metrics", True) or row.get("unit_type") in {
            "display_equation", "figure", "table", "table_cell",
        }:
            continue
        norm_ocr = {"unit_type": row["unit_type"], "text": row.get("ocr_text") or ""} if row.get("ocr_unit_id") else None
        norm_gold = {"unit_type": row["unit_type"], "text": row.get("gold_text") or ""} if row.get("gold_unit_id") else None
        raw_ocr = raw_ocr_units.get(row.get("ocr_unit_id")) if row.get("ocr_unit_id") else None
        raw_gold = raw_gold_units.get(row.get("gold_unit_id")) if row.get("gold_unit_id") else None
        if row["operation"] != "match" or raw_ocr is None or raw_gold is None:
            status = "excluded"
            raw_distance = norm_distance = None
            raw_rate = norm_rate = None
        else:
            raw_distance, raw_len, _ = _unit_error(row, raw_ocr, raw_gold)
            norm_distance, norm_len, _ = _unit_error(row, norm_ocr, norm_gold)
            raw_rate = raw_distance / raw_len if raw_len else (0.0 if not raw_distance else None)
            norm_rate = norm_distance / norm_len if norm_len else (0.0 if not norm_distance else None)
            if norm_distance == 0:
                status = "perfect"
            elif norm_distance < raw_distance:
                status = "better"
            elif norm_distance > raw_distance:
                status = "worse"
            else:
                status = "same"
        outcomes[row["unit_type"]][status] += 1
        per_unit.append({
            "unit_type": row["unit_type"], "ocr_unit_id": row.get("ocr_unit_id"),
            "gold_unit_id": row.get("gold_unit_id"), "status": status,
            "raw_edit_distance": raw_distance, "normalized_edit_distance": norm_distance,
            "raw_cer": round(raw_rate, 6) if raw_rate is not None else None,
            "normalized_cer": round(norm_rate, 6) if norm_rate is not None else None,
        })
    status_counts = ("better", "worse", "same", "perfect", "excluded")
    return {
        "overall": {key: sum(group[key] for group in outcomes.values()) for key in status_counts},
        "by_unit_type": {
            kind: {key: values[key] for key in status_counts}
            for kind, values in sorted(outcomes.items())
        },
        "units": per_unit,
    }


def _confusion_table(rows, raw_ocr_units, raw_gold_units, limit=50):
    """Return the most frequent raw gold-to-OCR character substitutions."""
    confusion = Counter()
    for row in rows:
        if not row.get("count_in_metrics", True) or row.get("operation") != "match":
            continue
        ocr = raw_ocr_units.get(row.get("ocr_unit_id"))
        gold = raw_gold_units.get(row.get("gold_unit_id"))
        if ocr is None or gold is None:
            continue
        edits, _, _ = edit_alignment(_records(gold), _records(ocr))
        for edit in edits:
            if edit["operation"] == "substitution":
                confusion[(edit.get("gold") or "", edit.get("ocr") or "", edit.get("category") or "other_text")] += 1
    return [
        {"gold": gold, "ocr": ocr, "category": category, "count": count}
        for (gold, ocr, category), count in confusion.most_common(limit)
    ]


def _equal_index_map(left, right):
    """Map characters that SequenceMatcher considers unchanged between strings."""
    mapping = {}
    for block in SequenceMatcher(a=left, b=right, autojunk=False).get_matching_blocks():
        for offset in range(block.size):
            mapping[block.a + offset] = block.b + offset
    return mapping


def normalization_harm(raw_ocr, raw_gold, normalized_ocr, normalized_gold):
    """Among raw OCR characters correct against raw gold, count normalization regressions."""
    raw_ocr = [char for char in raw_ocr if not char.isspace()]
    raw_gold = [char for char in raw_gold if not char.isspace()]
    norm_ocr = [char for char in normalized_ocr if not char.isspace()]
    norm_gold = [char for char in normalized_gold if not char.isspace()]
    raw_correct = []
    for block in SequenceMatcher(a=raw_gold, b=raw_ocr, autojunk=False).get_matching_blocks():
        raw_correct.extend((block.b + offset, block.a + offset) for offset in range(block.size))
    ocr_map = _equal_index_map(raw_ocr, norm_ocr)
    gold_map = _equal_index_map(raw_gold, norm_gold)
    damaged = 0
    for oi, gi in raw_correct:
        ni, ng = ocr_map.get(oi), gold_map.get(gi)
        if ni is None or ng is None or norm_ocr[ni] != norm_gold[ng]:
            damaged += 1
    return {
        "raw_correct_character_count": len(raw_correct),
        "correct_characters_wrongly_changed": damaged,
        "share_wrongly_changed": round(damaged / len(raw_correct), 6) if raw_correct else None,
        "definition": "A raw OCR/gold character match is counted as damaged if normalization does not preserve a matching normalized OCR/gold character.",
    }


def evaluate_pipeline(raw_rows, normalized_rows, raw_ocr_document, raw_gold_document,
                      normalized_ocr_document, normalized_gold_document,
                      raw_ocr_markdown, raw_gold_markdown,
                      normalized_ocr_markdown, normalized_gold_markdown,
                      *, low_error_threshold=0.05, audit_rows=None,
                      document_name="document", min_similarity=0.35,
                      structure_report=None, taxonomy_report=None):
    """Build baseline, normalization outcome, error, and audit quality metrics.

    Raw pairs measure OCR as received. Normalized pairs measure the effect of
    deterministic normalization on those same documents.
    """
    raw_ocr_units, raw_gold_units = _unit_lookup(raw_ocr_document), _unit_lookup(raw_gold_document)
    norm_ocr_units, norm_gold_units = _unit_lookup(normalized_ocr_document), _unit_lookup(normalized_gold_document)
    raw_metrics = _evaluate_pairs(raw_rows, raw_ocr_units, raw_gold_units)
    normalized_metrics = _evaluate_pairs(normalized_rows, norm_ocr_units, norm_gold_units)
    raw_exact_metrics = _exact_match_metrics(raw_rows)
    normalized_exact_metrics = _exact_match_metrics(normalized_rows)
    raw_mme = multi_level_math_evaluation(raw_rows, variant="raw")
    normalized_mme = multi_level_math_evaluation(normalized_rows, variant="normalized")
    raw_reading_order = _reading_order(raw_ocr_document, raw_gold_document, min_similarity=min_similarity)
    normalized_reading_order = _reading_order(
        normalized_ocr_document, normalized_gold_document, min_similarity=min_similarity
    )
    outcomes = _outcome_report(normalized_rows, raw_ocr_units, raw_gold_units)
    raw_cer = raw_metrics["overall"]["cer"]
    raw_error_distribution = _error_distribution(raw_rows)
    return {
        "alignment_backend": SIMILARITY_BACKEND,
        "raw_do_nothing_baseline": raw_metrics,
        "normalized_ocr_vs_normalized_gold": normalized_metrics,
        "raw_mixed_script_cer": raw_metrics,
        "normalized_mixed_script_cer": normalized_metrics,
        "raw_multi_level_math_evaluation": raw_mme,
        "normalized_multi_level_math_evaluation": normalized_mme,
        "exact_match_before_normalization": raw_exact_metrics["exact_match"],
        "exact_match_after_normalization": normalized_exact_metrics["exact_match"],
        "reading_order_after_normalization": normalized_reading_order,
        "structural_metrics": {
            "raw": {
                "unit_level": _alignment_coverage(raw_rows),
                "question_accuracy": _question_accuracy(raw_rows, raw_ocr_units, raw_gold_units),
                "reading_order_accuracy": raw_reading_order.get("accuracy_proxy"),
            },
            "normalized": _structural_metrics(
                normalized_rows, norm_ocr_units, norm_gold_units,
                normalized_reading_order, structure_report=structure_report,
                normalized_mme=normalized_mme, taxonomy_report=taxonomy_report,
                document_name=document_name,
            ),
        },
        "alignment_quality": {
            "raw_coverage": _alignment_coverage(raw_rows),
            "normalized_coverage": _alignment_coverage(normalized_rows),
            "manual_review": _manual_alignment_review(audit_rows or []),
        },
        "unit_outcomes_after_normalization": outcomes,
        "normalization_correct_character_harm": normalization_harm(
            raw_ocr_markdown, raw_gold_markdown,
            normalized_ocr_markdown, normalized_gold_markdown,
        ),
        "top_50_gold_to_ocr_character_confusions_raw": _confusion_table(raw_rows, raw_ocr_units, raw_gold_units),
        "error_distribution_raw": {
            "document": document_name,
            "by_document": {document_name: raw_error_distribution},
        },
        "excluded_unit_fraction": {
            "raw": _excluded_summary(raw_rows),
            "normalized": _excluded_summary(normalized_rows),
        },
        "gate": {
            "raw_cer_threshold": low_error_threshold,
            "raw_cer_is_low": raw_cer is not None and raw_cer <= low_error_threshold,
            "recommendation": "prioritize_detection_and_guards" if raw_cer is not None and raw_cer <= low_error_threshold else "correction_may_be_valuable",
        },
        "notes": {
            "cer_classes": "Mixed-script CER compares only CJK and Latin characters outside inline/display dollar math within aligned units; figures, tables, equation text, and structural labels are excluded.",
            "math_evaluation": "MME runs after the existing unit alignment for raw and normalized variants; inline equations pair by position within each unit, and display equations use their aligned equation rows.",
            "raw_baseline": "OCR input is measured before shared style normalization; gold TeX has only been structurally converted to Markdown.",
            "unit_outcomes": "better/worse/same compare mixed-script CER edit distance before and after normalization; perfect means zero normalized edit distance.",
        },
    }


def _excluded_summary(rows):
    """Report the number and share of eligible unit sides excluded from scoring."""
    eligible = [row for row in rows if row.get("count_in_metrics", True)]
    total_sides = sum(bool(row.get("ocr_unit_id")) + bool(row.get("gold_unit_id")) for row in eligible)
    excluded_sides = sum(
        bool(row.get("ocr_unit_id")) + bool(row.get("gold_unit_id"))
        for row in eligible if row.get("excluded")
    )
    return {
        "excluded_side_units": excluded_sides,
        "total_side_units": total_sides,
        "fraction": round(excluded_sides / total_sides, 6) if total_sides else 0.0,
    }
