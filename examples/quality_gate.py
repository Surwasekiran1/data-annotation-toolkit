"""Validate a COCO bounding-box file before training."""
import argparse
import json
from pathlib import Path
from annotation_qc import parse, validate

def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    args = p.parse_args()
    try:
        images = parse(args.input.read_text(encoding="utf-8"), "coco")
    except json.JSONDecodeError as exc:
        p.error(f"{args.input}: invalid JSON at line {exc.lineno} column {exc.colno}: {exc.msg}")
    except KeyError as exc:
        p.error(f"{args.input}: missing COCO field or reference: {exc.args[0]}")
    except (OSError, ValueError) as exc:
        p.error(f"{args.input}: {exc}")
    report = validate(images)
    print(json.dumps(report, indent=2))
    return int(any(f["issue"] in ("invalid box", "duplicate box") for f in report["findings"]))

if __name__ == "__main__":
    raise SystemExit(main())
