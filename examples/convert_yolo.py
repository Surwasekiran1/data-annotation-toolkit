"""Convert two synthetic YOLO boxes to COCO and check the return trip."""
import json

from annotation_qc import export, parse, validate


def main():
    classes = ["tree", "bench"]
    labels = "0 .25 .5 .25 .5\n1 .75 .5 .25 .25"
    images = parse(labels, "yolo", name="park.jpg", width=640, height=480,
                   classes=classes)
    assert not validate(images)["findings"]
    coco = export(images, "coco")

    # Use the returned class list: the exporter can assign new numeric IDs.
    yolo = json.loads(export(parse(coco, "coco"), "yolo"))
    restored = parse(yolo["labels"], "yolo", name=yolo["filename"],
                     width=yolo["width"], height=yolo["height"],
                     classes=yolo["classes"])
    assert [box.label for box in restored[0].boxes] == ["tree", "bench"]
    assert restored == images
    print(coco)


if __name__ == "__main__":
    main()
