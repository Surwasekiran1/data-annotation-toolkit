import unittest
import json
from pathlib import Path
from dataset import parse, export, validate, Image, Box

class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.images=[Image("a.jpg",100,100,[Box("cat",10,20,30,40)])]
    def test_coco_roundtrip(self):
        self.assertEqual(parse(export(self.images,"coco"),"coco"),self.images)
    def test_cvat_roundtrip(self):
        self.assertEqual(parse(export(self.images,"cvat"),"cvat"),self.images)
    def test_voc_roundtrip(self):
        self.assertEqual(parse(export(self.images,"voc"),"voc"),self.images)

    def test_voc_right_edge_is_inclusive(self):
        sample = Path(__file__).parent / "examples" / "synthetic-voc.xml"
        images = parse(sample.read_text(encoding="utf-8"), "voc")
        self.assertEqual(images[0].boxes[0], Box("box", 90, 70, 10, 10))
        report = validate(images)
        self.assertEqual(report["boxes"], 2)
        self.assertEqual(report["findings"], [
            {"image": "synthetic.jpg", "box": 1, "issue": "invalid box"}
        ])

    def test_yolo_roundtrip(self):
        b=json.loads(export(self.images,"yolo"))
        result=parse(b["labels"],"yolo",name=b["filename"],width=b["width"],height=b["height"],classes=b["classes"])
        self.assertEqual(result[0].boxes[0].label,"cat")
        for k in ("x","y","w","h"):
            self.assertAlmostEqual(getattr(result[0].boxes[0],k),getattr(self.images[0].boxes[0],k))
    def test_duplicate(self):
        self.images[0].boxes*=2
        self.assertEqual(validate(self.images)["findings"][0]["issue"],"duplicate box")
    def test_empty(self):
        self.assertEqual(validate([Image("a",10,10,[])])["findings"][0]["issue"],"empty image")
    def test_invalid(self):
        self.images[0].boxes.append(Box("cat",90,0,20,20))
        with self.assertRaises(ValueError): export(self.images,"coco")
    def test_nonfinite(self):
        self.assertEqual(validate([Image("a",10,10,[Box("a",float("nan"),0,1,1)])])["findings"][0]["issue"],"invalid box")
    def test_unknown_format(self):
        with self.assertRaises(ValueError): parse("","unknown")
    def test_xml_entity(self):
        with self.assertRaises(ValueError): parse("<!DOCTYPE annotation><annotation/>","voc")
    def test_cvat_track(self):
        with self.assertRaises(ValueError): parse("<annotations><track/></annotations>","cvat")
    def test_multi_image_yolo(self):
        with self.assertRaises(ValueError): export(self.images*2,"yolo")
    def test_bad_class(self):
        with self.assertRaises(ValueError): parse("1 .5 .5 .2 .2","yolo",classes=["cat"])
    def test_bad_dimensions(self):
        with self.assertRaises(ValueError): parse("","yolo",width=0)
