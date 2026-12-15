from pathlib import Path

from paper_OOP.dataclasses import Exam
from dataclasses import asdict
from pathlib import Path
import json

class ExamSerializer:
    """Write exam data in the legacy ``asdict`` JSON representation."""
    def write(self, exam: Exam, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(exam), ensure_ascii=False, indent=2), encoding="utf-8")
