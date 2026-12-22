# Practical dataset quality tutorials

Install the released package with `python -m pip install annotation-qc-toolkit==2.0.0`. Clone this repository to access the examples.

## 1. Add a quality gate before model training

Run `python examples/quality_gate.py examples/synthetic-coco.json`. Expected: one image, one box, no findings, exit code 0. Duplicate or invalid boxes produce exit code 1. Empty images are reported but do not fail the gate. Malformed inputs also exit nonzero. Run the same command before your training step in CI; this is a generic integration, not an official integration with a training framework.

## 2. Convert YOLO to COCO

Run `python examples/convert_yolo.py > converted.json`. Supply actual image dimensions and class names when adapting the script. The output contains one image and one bounding box. On Windows PowerShell 5, use `Out-File -Encoding utf8` instead of redirection if needed.

## 3. Review CVAT or Pascal VOC exports

From the repository root, try the bundled synthetic CVAT image export. The
image name is invented; no image file is needed to validate the annotations.

```python
from pathlib import Path
from annotation_qc import inspect_cvat, parse, validate

xml = Path("examples/synthetic-cvat.xml").read_text(encoding="utf-8")
print(inspect_cvat(xml))
report = validate(parse(xml, "cvat"))
print(report["images"], report["boxes"])
for finding in report["findings"]:
    print(finding)
```

Expected output:

```text
{'classes': {'circle': 2, 'square': 2}, 'invalid': 2}
1 4
{'image': 'synthetic.png', 'box': 2, 'issue': 'invalid box'}
{'image': 'synthetic.png', 'box': 3, 'issue': 'invalid box'}
```

Both reports count all four boxes, including the two invalid ones. The box
indices are zero-based: box 2 sticks out past the right edge, and box 3 has
zero width. The first two boxes are valid, including the one ending exactly
at the image boundary.

To try this with your own export, replace the example path with your
image-level CVAT bounding-box XML.

For Pascal VOC use "voc" and one image XML file. CVAT tracks, polygons and segmentation are unsupported. Empty images may be intentional negatives. Conversion does not preserve arbitrary metadata. Never upload confidential data to a public dashboard.

## 4. Add a GitHub Actions gate

After checkout and Python setup, add these steps to your own workflow:

```yaml
- run: python -m pip install annotation-qc-toolkit==2.0.0
- run: python examples/quality_gate.py examples/synthetic-coco.json
```

Copy the example script into your own repository and substitute your dataset path. This is an example only; no external adoption is claimed.
