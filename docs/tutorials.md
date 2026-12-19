# Practical dataset quality tutorials

Install the released package with `python -m pip install annotation-qc-toolkit==2.0.0`. Clone this repository to access the examples.

## 1. Add a quality gate before model training

Run `python examples/quality_gate.py examples/synthetic-coco.json`. Expected: one image, one box, no findings, exit code 0. Duplicate or invalid boxes produce exit code 1. Empty images are reported but do not fail the gate. Malformed inputs also exit nonzero. Run the same command before your training step in CI; this is a generic integration, not an official integration with a training framework.

## 2. Convert YOLO to COCO

Run these commands from the repository root:

```sh
python examples/convert_yolo.py > converted.json
python examples/quality_gate.py converted.json
```

The synthetic 640 × 480 image has two boxes. A YOLO class ID is an index into the supplied list: in this example, `["tree", "bench"]`. The toolkit exports the labels it finds in alphabetical order, so the COCO IDs differ:

| Object | Input YOLO class ID | Exported COCO `category_id` |
| --- | ---: | ---: |
| tree | 0 | 1 |
| bench | 1 | 0 |

Read each COCO annotation's `category_id` against the file's `categories` list. When converting back to YOLO, pass the exported `classes` list (`["bench", "tree"]`), not the original one. The script checks that both labels and boxes survive the round trip before printing the COCO JSON. The quality gate should report one image, two boxes, and no findings.

Use your own image dimensions and input class list when adapting the example. In Windows PowerShell 5, run the first command via `cmd /c "python examples/convert_yolo.py > converted.json"` to keep the redirected JSON readable by the second command.

## 3. Review CVAT or Pascal VOC exports

Export image-level bounding boxes from your annotation tool, then use:

```python
from pathlib import Path
from annotation_qc import parse, validate
images = parse(Path("annotations.xml").read_text(encoding="utf-8"), "cvat")
print(validate(images))
```

For Pascal VOC use "voc" and one image XML file. CVAT tracks, polygons and segmentation are unsupported. Empty images may be intentional negatives. Conversion does not preserve arbitrary metadata. Never upload confidential data to a public dashboard.

## 4. Add a GitHub Actions gate

After checkout and Python setup, add these steps to your own workflow:

```yaml
- run: python -m pip install annotation-qc-toolkit==2.0.0
- run: python examples/quality_gate.py examples/synthetic-coco.json
```

Copy the example script into your own repository and substitute your dataset path. This is an example only; no external adoption is claimed.
