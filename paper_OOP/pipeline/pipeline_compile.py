"""Markdown parsing, rendering, and TeX compilation checks."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path


class CompileStage:
    """Compile selected Markdown documents with XeLaTeX or LuaLaTeX."""

    def __init__(self, timeout_seconds=180):
        self.timeout_seconds = timeout_seconds

    def run(self, markdown, label, output_dir):
        """Parse, render, and compile one document; return a structured result."""
        result = {
            "label": label,
            "parse_success": False,
            "render_success": False,
            "compile_attempted": False,
            "compile_success": False,
            "engine": None,
            "error": None,
        }
        try:
            from json_interface.markdown_parser import MarkdownExamParser
            from latex_converter.latex_renderer import LatexRenderer, RenderOptions

            without_figure_paths = re.sub(
                r"\\includegraphics(?:\[[^\]]*\])?\{[^{}]*\}",
                "[FIGURE]",
                markdown,
            )
            exam = MarkdownExamParser().parse(without_figure_paths, f"{label}.md")
            result["parse_success"] = True
            tex = LatexRenderer(RenderOptions(figures="placeholder")).render(exam.to_dict())
            result["render_success"] = True
        except Exception as exc:
            result["error"] = f"Markdown parse/render failed: {type(exc).__name__}: {exc}"
            return result

        check_dir = Path(output_dir) / "compile_checks" / label
        check_dir.mkdir(parents=True, exist_ok=True)
        tex_path = check_dir / f"{label}.tex"
        tex_path.write_text(tex, encoding="utf-8")
        engine = shutil.which("xelatex") or shutil.which("lualatex")
        result["engine"] = Path(engine).name if engine else None
        if not engine:
            result["error"] = "XeLaTeX/LuaLaTeX not installed"
            return result

        result["compile_attempted"] = True
        try:
            completed = subprocess.run(
                [
                    engine,
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    "-file-line-error",
                    f"-output-directory={check_dir.resolve()}",
                    str(tex_path.resolve()),
                ],
                cwd=check_dir,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
            pdf_path = check_dir / f"{label}.pdf"
            result["compile_success"] = (
                completed.returncode == 0
                and pdf_path.is_file()
                and pdf_path.stat().st_size > 0
            )
            if not result["compile_success"]:
                result["error"] = self._compile_error(check_dir, completed)
        except (OSError, subprocess.TimeoutExpired) as exc:
            result["error"] = f"TeX compile failed: {type(exc).__name__}: {exc}"
        return result

    @staticmethod
    def _compile_error(check_dir, completed):
        """Prefer a short list of TeX log errors to a large process transcript."""
        log_path = Path(check_dir) / f"{Path(check_dir).name}.log"
        if log_path.is_file():
            errors = [
                line.strip()
                for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if line.startswith("!")
            ][:5]
            if errors:
                return " | ".join(errors)
        return (completed.stderr or completed.stdout)[-1200:]
