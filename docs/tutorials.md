# Practical dataset quality tutorials

Install the released package with `python -m pip install annotation-qc-toolkit==2.0.0`. Clone this repository to access the examples.

## 1. Add a quality gate before model training

Run `python examples/quality_gate.py examples/synthetic-coco.json`. Expected: one image, one box, no findings, exit code 0. Duplicate or invalid boxes produce exit code 1. Empty images are reported but do not fail the gate. Malformed inputs also exit nonzero. Run the same command before your training step in CI; this is a generic integration, not an official integration with a training framework.

## 2. Convert YOLO to COCO

Run `python examples/convert_yolo.py > converted.json`. Supply actual image dimensions and class names when adapting the script. The output contains one image and one bounding box. On Windows PowerShell 5, use `Out-File -Encoding utf8` instead of redirection if needed.

## 3. Review CVAT or Pascal VOC exports

Export image-level bounding boxes from your annotation tool, then use:

```python
from pathlib import Path
from annotation_qc import parse, validate
images = parse(Path("annotations.xml").read_text(encoding="utf-8"), "cvat")
print(validate(images))
```

For Pascal VOC use "voc" and one image XML file. CVAT tracks, polygons and segmentation are unsupported. Empty images may be intentional negatives. Conversion does not preserve arbitrary metadata. Never upload confidential data to a public dashboard.

Try the synthetic Pascal VOC sample from the repository root:

```python
from pathlib import Path
from annotation_qc import parse, validate

xml = Path("examples/synthetic-voc.xml").read_text(encoding="utf-8")
print(validate(parse(xml, "voc"))["findings"])
```

Expect one finding, `[{'image': 'synthetic.jpg', 'box': 1, 'issue': 'invalid box'}]`.
VOC coordinates start at 1 and include the last pixel. The first box ends
at column 100 of a 100-pixel-wide image. The second ends at column 101,
so the report flags it at zero-based index 1.

## 4. Add a GitHub Actions gate

After checkout and Python setup, add these steps to your own workflow:

```yaml
- run: python -m pip install annotation-qc-toolkit==2.0.0
- run: python examples/quality_gate.py examples/synthetic-coco.json
```

Copy the example script into your own repository and substitute your dataset path. This is an example only; no external adoption is claimed.
