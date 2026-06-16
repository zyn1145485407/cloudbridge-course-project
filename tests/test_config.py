import tempfile
import unittest
from pathlib import Path

from cloudbridge.config import _find_competition_dir


class ConfigDiscoveryTests(unittest.TestCase):
    def test_finds_competition_files_in_nested_course_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            desktop = Path(tmp)
            data_dir = desktop / "机器学习课设" / "赛事"
            data_dir.mkdir(parents=True)
            for name in ("KownledgeBase.zip", "question_public.csv", "submission_example.csv"):
                (data_dir / name).write_text("", encoding="utf-8")

            self.assertEqual(_find_competition_dir(desktop), data_dir)


if __name__ == "__main__":
    unittest.main()
