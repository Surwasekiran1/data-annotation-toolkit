import unittest
from pathlib import Path

from annotation_qc import inspect_cvat, inspect_yolo, parse, validate

class PublicAPITests(unittest.TestCase):
    def test_yolo(self):
        self.assertEqual(inspect_yolo("0 .5 .5 .2 .2")["valid"], 1)
    def test_cvat(self):
        self.assertEqual(inspect_cvat("<annotations/>")["invalid"], 0)

    def test_synthetic_cvat_walkthrough(self):
        example = Path(__file__).with_name("examples") / "synthetic-cvat.xml"
        xml = example.read_text(encoding="utf-8")
        classes = {"circle": 2, "square": 2}
        self.assertEqual(inspect_cvat(xml), {"classes": classes, "invalid": 2})

        report = validate(parse(xml, "cvat"))
        self.assertEqual(
            report,
            {
                "images": 1,
                "boxes": 4,
                "classes": classes,
                "findings": [
                    {"image": "synthetic.png", "box": 2, "issue": "invalid box"},
                    {"image": "synthetic.png", "box": 3, "issue": "invalid box"},
                ],
            },
        )
