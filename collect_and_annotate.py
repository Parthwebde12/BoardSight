"""Collect Commons images and label them with Grounding DINO."""

import argparse
import csv
import html
import json
import math
import re
import sys
from pathlib import Path
from urllib.parse import urlencode, urlparse


MODEL_ID = "IDEA-Research/grounding-dino-tiny"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
MAX_SAMPLE_SIZE = 150
DEFAULT_SAMPLE_SIZE = 20
MIN_IMAGE_SIDE = 800
PHASH_DISTANCE = 4
BOX_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.25
NMS_IOU_THRESHOLD = 0.5
CATEGORIES = (
    {"id": 1, "name": "integrated circuit"},
    {"id": 2, "name": "capacitor"},
    {"id": 3, "name": "connector"},
    {"id": 4, "name": "resistor"},
)
SEARCH_TERMS = (
    "circuit board components",
    "printed circuit board electronics",
    "computer motherboard circuit board",
    "printed circuit board close up",
    "electronic circuit board assembly",
    "printed circuit board PCB electronics",
    "computer motherboard components",
    "circuit board macro electronics",
    "electronic circuit board resistor capacitor",
)
LICENSE_COLUMNS = (
    "file_name",
    "title",
    "source_url",
    "license",
    "license_url",
    "artist",
)


def normalized_cxcywh_to_coco_bbox(box, image_width, image_height):
    """Convert normalized center boxes to clipped absolute COCO xywh boxes."""
    if len(box) != 4:
        raise ValueError("box must contain four values")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")

    values = tuple(float(value) for value in box)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("box values must be finite")

    center_x, center_y, width, height = values
    if width <= 0 or height <= 0:
        raise ValueError("box width and height must be positive")

    x_min = max(0.0, (center_x - width / 2) * image_width)
    y_min = max(0.0, (center_y - height / 2) * image_height)
    x_max = min(float(image_width), (center_x + width / 2) * image_width)
    y_max = min(float(image_height), (center_y + height / 2) * image_height)
    if x_max <= x_min or y_max <= y_min:
        return None

    return [x_min, y_min, x_max - x_min, y_max - y_min]


def _intersection_over_union(left, right):
    left_x, left_y, left_width, left_height = left
    right_x, right_y, right_width, right_height = right
    intersection_width = max(
        0.0,
        min(left_x + left_width, right_x + right_width) - max(left_x, right_x),
    )
    intersection_height = max(
        0.0,
        min(left_y + left_height, right_y + right_height)
        - max(left_y, right_y),
    )
    intersection = intersection_width * intersection_height
    union = (
        left_width * left_height
        + right_width * right_height
        - intersection
    )
    return intersection / union if union > 0 else 0.0


def classwise_nms(detections, iou_threshold=NMS_IOU_THRESHOLD):
    """Suppress overlapping detections independently for each category."""
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be between 0 and 1")

    categories = {detection["category_id"] for detection in detections}
    kept = []
    for category_id in categories:
        candidates = sorted(
            (
                detection
                for detection in detections
                if detection["category_id"] == category_id
            ),
            key=lambda detection: detection["score"],
            reverse=True,
        )
        while candidates:
            best = candidates.pop(0)
            kept.append(best)
            candidates = [
                candidate
                for candidate in candidates
                if _intersection_over_union(
                    best["bbox"], candidate["bbox"]
                )
                <= iou_threshold
            ]

    return sorted(
        kept,
        key=lambda detection: (
            -detection["score"],
            detection["category_id"],
            detection["bbox"],
        ),
    )


def _require_positive_id(value, field_name):
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value <= 0
    ):
        raise ValueError(f"{field_name} must be a positive integer")


def _validate_unique_ids(items, field_name):
    identifiers = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"{field_name} entries must be objects")
        _require_positive_id(item.get("id"), f"{field_name} id")
        identifiers.append(item["id"])
    if len(identifiers) != len(set(identifiers)):
        raise ValueError(f"duplicate {field_name} id")
    return set(identifiers)


def validate_coco(coco):
    """Raise ValueError when a COCO dataset violates the pipeline contract."""
    if not isinstance(coco, dict):
        raise ValueError("COCO dataset must be an object")

    images = coco.get("images")
    annotations = coco.get("annotations")
    categories = coco.get("categories")
    if not isinstance(images, list) or not images:
        raise ValueError("images must be a non-empty list")
    if not isinstance(annotations, list):
        raise ValueError("annotations must be a list")
    if not isinstance(categories, list) or not categories:
        raise ValueError("categories must be a non-empty list")

    image_ids = _validate_unique_ids(images, "image")
    _validate_unique_ids(annotations, "annotation")
    category_ids = _validate_unique_ids(categories, "category")

    for image in images:
        if (
            not isinstance(image.get("file_name"), str)
            or not image["file_name"]
        ):
            raise ValueError("image file_name must be a non-empty string")
        for dimension in ("width", "height"):
            value = image.get(dimension)
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
            ):
                raise ValueError(
                    f"image {dimension} must be a positive integer"
                )

    category_names = []
    for category in categories:
        if not isinstance(category.get("name"), str) or not category["name"]:
            raise ValueError("category name must be a non-empty string")
        category_names.append(category["name"])
    if len(category_names) != len(set(category_names)):
        raise ValueError("duplicate category name")

    images_by_id = {image["id"]: image for image in images}
    for annotation in annotations:
        image_id = annotation.get("image_id")
        category_id = annotation.get("category_id")
        _require_positive_id(image_id, "annotation image_id")
        _require_positive_id(category_id, "annotation category_id")
        if image_id not in image_ids:
            raise ValueError(f"unknown image_id: {image_id}")
        if category_id not in category_ids:
            raise ValueError(f"unknown category_id: {category_id}")

        bbox = annotation.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError("annotation bbox must contain four values")
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            for value in bbox
        ):
            raise ValueError("annotation bbox values must be finite numbers")
        x, y, width, height = bbox
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            raise ValueError("annotation bbox values are out of range")

        image = images_by_id[image_id]
        if (
            x + width > image["width"] + 1e-6
            or y + height > image["height"] + 1e-6
        ):
            raise ValueError("annotation bbox is outside image bounds")

        area = annotation.get("area")
        if (
            not isinstance(area, (int, float))
            or isinstance(area, bool)
            or not math.isfinite(area)
            or area <= 0
            or not math.isclose(
                area, width * height, rel_tol=1e-5, abs_tol=1e-5
            )
        ):
            raise ValueError("annotation area must equal bbox width * height")

        iscrowd = annotation.get("iscrowd")
        if not isinstance(iscrowd, int) or isinstance(iscrowd, bool):
            raise ValueError("annotation iscrowd must be 0 or 1")
        if iscrowd not in (0, 1):
            raise ValueError("annotation iscrowd must be 0 or 1")


def _plain_metadata(value):
    return html.unescape(re.sub(r"<[^>]*>", "", value or "")).strip()


def is_free_license(name):
    normalized = (name or "").strip().lower()
    return (
        "public domain" in normalized
        or "cc0" in normalized
        or re.search(r"\bcc\s*by(?:-sa)?(?:\s|$)", normalized) is not None
    )


def _commons_api_url(query, continuation):
    parameters = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrnamespace": 6,
        "gsrlimit": 50,
        "gsrsearch": query,
        "prop": "imageinfo",
        "iiprop": "url|size|extmetadata",
    }
    parameters.update(continuation)
    return f"{COMMONS_API}?{urlencode(parameters)}"


def _is_duplicate(image_hash, accepted_hashes):
    return any(
        image_hash - existing <= PHASH_DISTANCE
        for existing in accepted_hashes
    )


def collect_images(limit, raw_dir):
    """Download licensed, large, unique Commons images with Playwright."""
    from imagehash import phash
    from PIL import Image, UnidentifiedImageError
    from playwright.sync_api import sync_playwright

    raw_dir.mkdir(parents=True, exist_ok=True)
    collected = []
    seen_page_ids = set()
    accepted_hashes = []

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            context = browser.new_context(
                user_agent="BoardSight/0.1 "
                "(https://github.com/Parthwebde12/TraceAudit)"
            )
            request = context.request
            for search_term in SEARCH_TERMS:
                continuation = {}
                while len(collected) < limit:
                    response = request.get(
                        _commons_api_url(search_term, continuation),
                        timeout=60_000,
                    )
                    if not response.ok:
                        raise RuntimeError(
                            "Wikimedia Commons search failed with HTTP "
                            f"{response.status}"
                        )
                    payload = response.json()
                    pages = payload.get("query", {}).get("pages", {})
                    for page in sorted(
                        pages.values(), key=lambda item: item.get("pageid", 0)
                    ):
                        if len(collected) >= limit:
                            break
                        page_id = page.get("pageid")
                        if (
                            not isinstance(page_id, int)
                            or page_id in seen_page_ids
                        ):
                            continue
                        seen_page_ids.add(page_id)
                        image_info = (page.get("imageinfo") or [{}])[0]
                        metadata = image_info.get("extmetadata") or {}
                        license_name = _plain_metadata(
                            metadata.get("LicenseShortName", {}).get(
                                "value", ""
                            )
                        )
                        if not is_free_license(license_name):
                            continue

                        width = image_info.get("width", 0)
                        height = image_info.get("height", 0)
                        if (
                            not isinstance(width, int)
                            or not isinstance(height, int)
                            or min(width, height) < MIN_IMAGE_SIDE
                        ):
                            continue

                        image_url = image_info.get("url", "")
                        source_url = image_info.get("descriptionurl", "")
                        parsed_url = urlparse(image_url)
                        if (
                            parsed_url.hostname != "upload.wikimedia.org"
                            or not source_url
                        ):
                            continue
                        suffix = Path(parsed_url.path).suffix.lower()
                        if suffix not in (".jpg", ".jpeg", ".png", ".webp"):
                            continue

                        download = request.get(image_url, timeout=60_000)
                        if not download.ok:
                            print(
                                f"Skipping unavailable image {page_id}: "
                                f"HTTP {download.status}",
                                file=sys.stderr,
                            )
                            continue

                        file_name = f"commons_{page_id}{suffix}"
                        image_path = raw_dir / file_name
                        temporary_path = image_path.with_suffix(
                            image_path.suffix + ".part"
                        )
                        temporary_path.write_bytes(download.body())
                        try:
                            with Image.open(temporary_path) as image:
                                image.verify()
                            with Image.open(temporary_path) as image:
                                actual_width, actual_height = image.size
                                if (
                                    min(actual_width, actual_height)
                                    < MIN_IMAGE_SIDE
                                ):
                                    temporary_path.unlink()
                                    continue
                                image_hash = phash(image.convert("RGB"))
                        except (OSError, UnidentifiedImageError) as error:
                            temporary_path.unlink(missing_ok=True)
                            print(
                                "Skipping unreadable image "
                                f"{page_id}: {error}",
                                file=sys.stderr,
                            )
                            continue

                        if _is_duplicate(image_hash, accepted_hashes):
                            temporary_path.unlink()
                            continue
                        temporary_path.replace(image_path)
                        accepted_hashes.append(image_hash)

                        license_url = _plain_metadata(
                            metadata.get("LicenseUrl", {}).get("value", "")
                        )
                        collected.append(
                            {
                                "id": page_id,
                                "file_name": (raw_dir / file_name).as_posix(),
                                "width": actual_width,
                                "height": actual_height,
                                "title": _plain_metadata(
                                    page.get("title", "")
                                ),
                                "source_url": source_url,
                                "license": license_name,
                                "license_url": license_url,
                                "artist": _plain_metadata(
                                    metadata.get("Artist", {}).get("value", "")
                                ),
                                "local_path": image_path,
                            }
                        )
                        print(
                            f"Collected {len(collected)}/{limit}: "
                            f"{file_name}"
                        )

                    next_continuation = payload.get("continue")
                    if not next_continuation or len(collected) >= limit:
                        break
                    continuation = next_continuation
            context.close()
        finally:
            browser.close()

    return collected


def write_licenses_csv(images, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=LICENSE_COLUMNS)
        writer.writeheader()
        for image in images:
            writer.writerow(
                {
                    "file_name": image["file_name"],
                    "title": image["title"],
                    "source_url": image["source_url"],
                    "license": image["license"],
                    "license_url": image["license_url"],
                    "artist": image["artist"],
                }
            )


def load_grounding_dino():
    import torch
    from transformers import (
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Grounding DINO requires a Kaggle GPU; enable a GPU accelerator."
        )
    device = torch.device("cuda")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID)
    model.to(device)
    model.eval()
    return processor, model, device


def label_image(
    image_path,
    processor,
    model,
    device,
    box_threshold,
    text_threshold,
    nms_iou_threshold,
):
    """Run one prompt per category and convert DINO boxes to COCO xywh."""
    import torch
    from PIL import Image

    detections = []
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    image_width, image_height = image.size

    for category in CATEGORIES:
        inputs = processor(
            images=image,
            text=[[category["name"]]],
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
        result = processor.post_process_grounded_object_detection(
            outputs,
            input_ids=inputs["input_ids"],
            threshold=box_threshold,
            text_threshold=text_threshold,
        )[0]
        for box, score in zip(result["boxes"], result["scores"]):
            x_min, y_min, x_max, y_max = (
                float(value) for value in box.tolist()
            )
            normalized_box = (
                (x_min + x_max) / 2,
                (y_min + y_max) / 2,
                x_max - x_min,
                y_max - y_min,
            )
            bbox = normalized_cxcywh_to_coco_bbox(
                normalized_box,
                image_width=image_width,
                image_height=image_height,
            )
            if bbox is None:
                continue
            detections.append(
                {
                    "category_id": category["id"],
                    "bbox": bbox,
                    "score": float(score),
                }
            )

    return classwise_nms(detections, iou_threshold=nms_iou_threshold)


def draw_box_preview(image_path, annotations, preview_path):
    from PIL import Image, ImageDraw

    category_names = {item["id"]: item["name"] for item in CATEGORIES}
    with Image.open(image_path) as source:
        preview = source.convert("RGB")
    draw = ImageDraw.Draw(preview)
    for annotation in annotations:
        x, y, width, height = annotation["bbox"]
        draw.rectangle(
            (x, y, x + width, y + height),
            outline="red",
            width=max(2, preview.width // 500),
        )
        draw.text(
            (x, max(0, y - 14)),
            (
                f"{category_names[annotation['category_id']]} "
                f"{annotation['score']:.2f}"
            ),
            fill="red",
        )
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    preview.save(preview_path)


def _write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(content, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Collect and label up to 150 freely licensed board images."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help="Sample size (1-150); defaults to the reviewed 20-image sample.",
    )
    parser.add_argument(
        "--box-threshold",
        type=float,
        default=BOX_THRESHOLD,
        help="Grounding DINO box confidence threshold.",
    )
    parser.add_argument(
        "--text-threshold",
        type=float,
        default=TEXT_THRESHOLD,
        help="Grounding DINO text confidence threshold.",
    )
    parser.add_argument(
        "--nms-iou-threshold",
        type=float,
        default=NMS_IOU_THRESHOLD,
        help="Per-class non-maximum suppression IoU threshold.",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not 1 <= args.limit <= MAX_SAMPLE_SIZE:
        raise SystemExit(
            f"--limit must be between 1 and {MAX_SAMPLE_SIZE}"
        )
    if not 0 <= args.box_threshold <= 1:
        raise SystemExit("--box-threshold must be between 0 and 1")
    if not 0 <= args.text_threshold <= 1:
        raise SystemExit("--text-threshold must be between 0 and 1")
    if not 0 <= args.nms_iou_threshold <= 1:
        raise SystemExit("--nms-iou-threshold must be between 0 and 1")

    images = collect_images(args.limit, Path("data/raw"))
    write_licenses_csv(images, Path("data/licenses.csv"))
    if len(images) != args.limit:
        raise RuntimeError(
            f"Only collected {len(images)} of {args.limit} requested images. "
            "Check network access or adjust the Wikimedia search terms."
        )

    processor, model, device = load_grounding_dino()
    coco_images = []
    annotations = []
    next_annotation_id = 1
    preview_dir = Path("data/preview")
    for image_id, image in enumerate(images, start=1):
        coco_images.append(
            {
                "id": image_id,
                "file_name": image["file_name"],
                "width": image["width"],
                "height": image["height"],
            }
        )
        detections = label_image(
            image["local_path"],
            processor,
            model,
            device,
            args.box_threshold,
            args.text_threshold,
            args.nms_iou_threshold,
        )
        image_annotations = []
        for detection in detections:
            bbox = detection["bbox"]
            annotation = {
                "id": next_annotation_id,
                "image_id": image_id,
                "category_id": detection["category_id"],
                "bbox": bbox,
                "area": bbox[2] * bbox[3],
                "iscrowd": 0,
                "score": detection["score"],
            }
            annotations.append(annotation)
            image_annotations.append(annotation)
            next_annotation_id += 1
        draw_box_preview(
            image["local_path"],
            image_annotations,
            preview_dir / Path(image["file_name"]).name,
        )
        print(
            f"Labeled image {image_id}/{len(images)} "
            f"with {len(image_annotations)} detections"
        )

    if not annotations:
        raise RuntimeError(
            "Grounding DINO found no components. Adjust the prompts or "
            "thresholds and rerun the 20-image sample."
        )

    coco = {
        "images": coco_images,
        "annotations": annotations,
        "categories": list(CATEGORIES),
    }
    annotations_dir = Path("data/annotations")
    _write_json(annotations_dir / "coco_raw.json", coco)
    validate_coco(coco)
    _write_json(annotations_dir / "coco_clean.json", coco)
    print(
        f"Validated {len(coco_images)} images and {len(annotations)} "
        f"annotations. Review boxes in {preview_dir} before collecting more."
    )


if __name__ == "__main__":
    main()
