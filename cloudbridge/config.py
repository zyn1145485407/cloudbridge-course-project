from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_dir: Path
    knowledge_zip: Path
    question_csv: Path
    submission_example_csv: Path
    outputs_dir: Path

    @classmethod
    def discover(cls, root: Path | None = None) -> "ProjectPaths":
        root = (root or Path(__file__).resolve().parents[2]).resolve()
        desktop = Path.home() / "Desktop"
        data_dir = _find_competition_dir(desktop)
        outputs_dir = root / "outputs"
        return cls(
            root=root,
            data_dir=data_dir,
            knowledge_zip=data_dir / "KownledgeBase.zip",
            question_csv=data_dir / "question_public.csv",
            submission_example_csv=data_dir / "submission_example.csv",
            outputs_dir=outputs_dir,
        )


def _find_competition_dir(desktop: Path) -> Path:
    required = {"KownledgeBase.zip", "question_public.csv", "submission_example.csv"}
    candidates = [path for path in desktop.iterdir() if path.is_dir()]
    candidates.extend(path for path in desktop.rglob("*") if path.is_dir())
    for path in candidates:
        names = {child.name for child in path.iterdir()}
        if required <= names:
            return path
    raise FileNotFoundError("未在桌面找到包含赛事数据的文件夹。")
