"""Detect layout, numbering, and media-placement errors between questions."""

import json
from difflib import SequenceMatcher


class StructuralErrorDetector:
    """Compare two already-paired questions and describe their structural errors."""

    def detect(self, ocr_question, reference_question):
        """Return findings for question numbers, block order, labels, and media."""
        errors = []
        ocr_number = ocr_question.get("number")
        reference_number = reference_question.get("number")
        if ocr_number != reference_number:
            errors.append(self._error(
                "question_number_mismatch", "question",
                {"ocr": ocr_number, "reference": reference_number},
            ))

        ocr_blocks = ocr_question.get("blocks", [])
        reference_blocks = reference_question.get("blocks", [])
        matcher = SequenceMatcher(
            a=[self._block_kind(block) for block in ocr_blocks],
            b=[self._block_kind(block) for block in reference_blocks],
            autojunk=False,
        )
        for tag, oi1, oi2, ri1, ri2 in matcher.get_opcodes():
            if tag == "equal":
                for oi, ri in zip(range(oi1, oi2), range(ri1, ri2)):
                    self._check_label(errors, ocr_blocks[oi], reference_blocks[ri], ri)
            elif tag == "replace":
                self._check_replacements(errors, ocr_blocks, reference_blocks, oi1, oi2, ri1, ri2)
            elif tag == "delete":
                for oi in range(oi1, oi2):
                    kind = self._block_kind(ocr_blocks[oi])
                    error_type = {
                        "table": "unexpected_table",
                        "figure": "unexpected_figure",
                    }.get(kind, "extra_block_in_ocr")
                    errors.append(self._error(error_type, f"block[{oi}]", {"kind": kind}))
            else:
                for ri in range(ri1, ri2):
                    kind = self._block_kind(reference_blocks[ri])
                    errors.append(self._missing_block(kind, ri))

        self._check_figure_positions(errors, ocr_blocks, reference_blocks)
        return self._deduplicate(errors)

    @staticmethod
    def _block_kind(block):
        """Get the structural type of a block, including unknown blocks."""
        return block.get("kind", "unknown")

    @staticmethod
    def _error(error_type, location, detail):
        """Create one report finding with a stable field layout."""
        return {"type": error_type, "location": location, "detail": detail}

    def _check_label(self, errors, ocr_block, reference_block, index):
        """Report changed choice, statement, or subquestion labels."""
        kind = self._block_kind(reference_block)
        if kind in {"choice", "statement", "sub_question"} and ocr_block.get("label") != reference_block.get("label"):
            errors.append(self._error(
                "block_number_or_label_mismatch", f"block[{index}]",
                {"kind": kind, "ocr": ocr_block.get("label"), "reference": reference_block.get("label")},
            ))

    def _check_replacements(self, errors, ocr_blocks, reference_blocks, oi1, oi2, ri1, ri2):
        """Explain replaced block kinds and report remaining extra or missing blocks."""
        paired = min(oi2 - oi1, ri2 - ri1)
        for offset in range(paired):
            oi, ri = oi1 + offset, ri1 + offset
            ocr_kind = self._block_kind(ocr_blocks[oi])
            reference_kind = self._block_kind(reference_blocks[ri])
            if reference_kind == "table" and ocr_kind != "table":
                error_type, location = "table_not_rendered", f"block[{ri}]"
            elif reference_kind == "figure" and ocr_kind != "figure":
                error_type, location = "figure_missing_or_misrendered", f"block[{ri}]"
            elif ocr_kind == "table" and reference_kind != "table":
                error_type, location = "unexpected_table", f"block[{oi}]"
            elif ocr_kind == "figure" and reference_kind != "figure":
                error_type, location = "unexpected_figure", f"block[{oi}]"
            else:
                error_type, location = "block_type_or_order_mismatch", f"block[{ri}]"
            errors.append(self._error(
                error_type, location,
                {"ocr_kind": ocr_kind, "reference_kind": reference_kind},
            ))
            if ocr_kind == reference_kind:
                self._check_label(errors, ocr_blocks[oi], reference_blocks[ri], ri)

        for oi in range(oi1 + paired, oi2):
            kind = self._block_kind(ocr_blocks[oi])
            errors.append(self._error("extra_block_in_ocr", f"block[{oi}]", {"kind": kind}))
        for ri in range(ri1 + paired, ri2):
            errors.append(self._missing_block(self._block_kind(reference_blocks[ri]), ri))

    def _missing_block(self, kind, index):
        """Choose a specific missing-table/figure error when possible."""
        error_type = {
            "table": "table_missing_in_ocr",
            "figure": "figure_missing_in_ocr",
        }.get(kind, "block_missing_in_ocr")
        return self._error(error_type, f"block[{index}]", {"kind": kind})

    def _check_figure_positions(self, errors, ocr_blocks, reference_blocks):
        """Flag figures moved relative to their neighboring block kinds."""
        ocr_figures = [i for i, block in enumerate(ocr_blocks) if self._block_kind(block) == "figure"]
        reference_figures = [i for i, block in enumerate(reference_blocks) if self._block_kind(block) == "figure"]
        if len(ocr_figures) != len(reference_figures):
            return
        for ocr_index, reference_index in zip(ocr_figures, reference_figures):
            ocr_neighbors = (
                self._block_kind(ocr_blocks[ocr_index - 1]) if ocr_index else None,
                self._block_kind(ocr_blocks[ocr_index + 1]) if ocr_index + 1 < len(ocr_blocks) else None,
            )
            reference_neighbors = (
                self._block_kind(reference_blocks[reference_index - 1]) if reference_index else None,
                self._block_kind(reference_blocks[reference_index + 1]) if reference_index + 1 < len(reference_blocks) else None,
            )
            if ocr_neighbors != reference_neighbors:
                errors.append(self._error(
                    "figure_misplaced", f"block[{reference_index}]",
                    {"ocr_index": ocr_index, "reference_index": reference_index},
                ))

    @staticmethod
    def _deduplicate(errors):
        """Remove duplicate findings without changing their order."""
        seen, unique = set(), []
        for error in errors:
            key = json.dumps(error, ensure_ascii=False, sort_keys=True)
            if key not in seen:
                seen.add(key)
                unique.append(error)
        return unique
