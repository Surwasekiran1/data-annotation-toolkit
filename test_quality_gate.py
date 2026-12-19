"""Exercise the quality gate as a command, using synthetic data only."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "examples" / "synthetic-coco.json"


class QualityGateTests(unittest.TestCase):
    def run_gate(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "boxes.json"
            path.write_text(text, encoding="utf-8")
            return subprocess.run(
                [sys.executable, "-m", "examples.quality_gate", str(path)],
                cwd=ROOT, capture_output=True, text=True,
            )

    def assert_input_error(self, text, expected):
        result = self.run_gate(text)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("boxes.json", result.stderr)
        self.assertIn(expected, result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_malformed_json(self):
        self.assert_input_error('{"images":\n}', "line 2 column 1")

    def test_missing_references(self):
        for field in ("image_id", "category_id"):
            with self.subTest(field=field):
                data = json.loads(SAMPLE.read_text(encoding="utf-8"))
                data["annotations"][0][field] = 999
                self.assert_input_error(json.dumps(data), f"unknown {field} 999")

    def test_reports_still_use_stdout_and_distinguish_bad_boxes(self):
        data = json.loads(SAMPLE.read_text(encoding="utf-8"))
        good = self.run_gate(json.dumps(data))
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertEqual(json.loads(good.stdout)["findings"], [])
        data["annotations"][0]["bbox"][2] = -1
        bad = self.run_gate(json.dumps(data))
        self.assertEqual(bad.returncode, 1, bad.stderr)
        self.assertEqual(json.loads(bad.stdout)["findings"][0]["issue"], "invalid box")
