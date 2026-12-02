"""COCO image loading, deterministic splits, and box-aware transforms."""

import json
import math
import random
from pathlib import Path

DEFAULT_IMAGE_SIZE = (512, 512)
MIN_VISIBLE_FRACTION = 0.5
LETTERBOX_VALUE = (114, 114, 114)


def _validated_affine_matrix(matrix):
    if len(matrix) != 2 or any(len(row) != 3 for row in matrix):
        raise ValueError("affine matrix must have shape 2x3")
    values = tuple(float(value) for row in matrix for value in row)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("affine matrix values must be finite")
    return (
        (values[0], values[1], values[2]),
        (values[3], values[4], values[5]),
    )


def compose_affine_matrices(outer, inner):
    """Return the matrix that applies inner first, then outer."""
    (a1, b1, c1), (d1, e1, f1) = _validated_affine_matrix(outer)
    (a2, b2, c2), (d2, e2, f2) = _validated_affine_matrix(inner)
    return (
        (
            a1 * a2 + b1 * d2,
            a1 * b2 + b1 * e2,
            a1 * c2 + b1 * f2 + c1,
        ),
        (
            d1 * a2 + e1 * d2,
            d1 * b2 + e1 * e2,
            d1 * c2 + e1 * f2 + f1,
        ),
    )


def letterbox_affine_matrix(
    source_width, source_height, target_width, target_height
):
    """Return a scale-and-pad matrix for a centered letterbox resize."""
    dimensions = (source_width, source_height, target_width, target_height)
    if any(not isinstance(value, int) or value <= 0 for value in dimensions):
        raise ValueError("image dimensions must be positive integers")

    scale = min(target_width / source_width, target_height / source_height)
    resized_width = max(1, round(source_width * scale))
    resized_height = max(1, round(source_height * scale))
    pad_left = (target_width - resized_width) // 2
    pad_top = (target_height - resized_height) // 2
    scale_x = resized_width / source_width
    scale_y = resized_height / source_height
    return (
        (scale_x, 0.0, float(pad_left)),
        (0.0, scale_y, float(pad_top)),
    )


def transform_bbox_xywh(
    bbox,
    affine_matrix,
    output_width,
    output_height,
    min_visible_fraction=MIN_VISIBLE_FRACTION,
):
    """Transform box corners, clip bounds, and drop small remnants."""
    if len(bbox) != 4:
        raise ValueError("bbox must contain x, y, width, and height")
    x, y, width, height = (float(value) for value in bbox)
    if not all(math.isfinite(value) for value in (x, y, width, height)):
        raise ValueError("bbox values must be finite")
    if width <= 0 or height <= 0:
        raise ValueError("bbox width and height must be positive")
    if output_width <= 0 or output_height <= 0:
        raise ValueError("output dimensions must be positive")
    if not 0 <= min_visible_fraction <= 1:
        raise ValueError("min_visible_fraction must be between 0 and 1")

    (a, b, c), (d, e, f) = _validated_affine_matrix(affine_matrix)
    corners = (
        (x, y),
        (x + width, y),
        (x + width, y + height),
        (x, y + height),
    )
    transformed = tuple(
        (a * corner_x + b * corner_y + c, d * corner_x + e * corner_y + f)
        for corner_x, corner_y in corners
    )
    x_min = min(point[0] for point in transformed)
    y_min = min(point[1] for point in transformed)
    x_max = max(point[0] for point in transformed)
    y_max = max(point[1] for point in transformed)
    transformed_area = (x_max - x_min) * (y_max - y_min)
    if transformed_area <= 0:
        return None

    clipped_x_min = max(0.0, x_min)
    clipped_y_min = max(0.0, y_min)
    clipped_x_max = min(float(output_width), x_max)
    clipped_y_max = min(float(output_height), y_max)
    clipped_width = clipped_x_max - clipped_x_min
    clipped_height = clipped_y_max - clipped_y_min
    if clipped_width <= 0 or clipped_height <= 0:
        return None

    visible_fraction = clipped_width * clipped_height / transformed_area
    if visible_fraction < min_visible_fraction:
        return None
    return [
        clipped_x_min,
        clipped_y_min,
        clipped_width,
        clipped_height,
    ]


def random_affine_matrix(
    width,
    height,
    rng=random,
    rotation_degrees=10.0,
    translation_fraction=0.1,
    scale_range=(0.9, 1.1),
):
    """Build one reproducible rotation, scale, and translation matrix."""
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    if rotation_degrees < 0 or translation_fraction < 0:
        raise ValueError("rotation and translation limits cannot be negative")
    min_scale, max_scale = scale_range
    if min_scale <= 0 or max_scale < min_scale:
        raise ValueError("scale_range must contain positive ordered values")

    angle = math.radians(rng.uniform(-rotation_degrees, rotation_degrees))
    scale = rng.uniform(min_scale, max_scale)
    cosine = scale * math.cos(angle)
    sine = scale * math.sin(angle)
    center_x = width / 2
    center_y = height / 2
    translate_x = (
        rng.uniform(-translation_fraction, translation_fraction) * width
    )
    translate_y = (
        rng.uniform(-translation_fraction, translation_fraction) * height
    )
    return (
        (
            cosine,
            -sine,
            (1 - cosine) * center_x + sine * center_y + translate_x,
        ),
        (
            sine,
            cosine,
            -sine * center_x + (1 - cosine) * center_y + translate_y,
        ),
    )


def warp_image(image, affine_matrix, output_width, output_height):
    import cv2
    import numpy as np

    return cv2.warpAffine(
        image,
        np.asarray(_validated_affine_matrix(affine_matrix), dtype=np.float32),
        (output_width, output_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=LETTERBOX_VALUE,
    )


def transform_mask(mask, affine_matrix, output_width, output_height):
    import cv2
    import numpy as np

    return cv2.warpAffine(
        mask,
        np.asarray(_validated_affine_matrix(affine_matrix), dtype=np.float32),
        (output_width, output_height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def split_image_ids(image_ids, val_fraction=0.2, seed=42):
    """Split unique image IDs before annotations are grouped into samples."""
    ids = list(image_ids)
    if len(ids) < 2:
        raise ValueError("at least two image IDs are required for a split")
    if len(set(ids)) != len(ids):
        raise ValueError("image IDs must be unique")
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")

    random.Random(seed).shuffle(ids)
    validation_count = min(
        len(ids) - 1,
        max(1, round(len(ids) * val_fraction)),
    )
    validation_ids = sorted(ids[:validation_count])
    train_ids = sorted(ids[validation_count:])
    return train_ids, validation_ids


def set_seed(seed):
    """Seed Python, NumPy, and PyTorch for repeatable data loading."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _seed_worker(worker_id):
    import numpy as np
    import torch

    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


class CocoDataset:
    """Map-style dataset returning RGB tensors and COCO xywh boxes."""

    def __init__(
        self,
        coco_path,
        image_root=".",
        image_ids=None,
        image_size=DEFAULT_IMAGE_SIZE,
        augment=False,
    ):
        self.coco_path = Path(coco_path)
        self.image_root = Path(image_root)
        self.image_width, self.image_height = image_size
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("image_size dimensions must be positive")
        self.augment = augment

        with self.coco_path.open(encoding="utf-8") as coco_file:
            coco = json.load(coco_file)
        if not isinstance(coco, dict):
            raise ValueError("COCO file must contain an object")
        images = coco.get("images")
        annotations = coco.get("annotations")
        if not isinstance(images, list) or not isinstance(annotations, list):
            raise ValueError(
                "COCO file must contain images and annotations lists"
            )

        self.images_by_id = {image["id"]: image for image in images}
        if len(self.images_by_id) != len(images):
            raise ValueError("COCO image IDs must be unique")
        selected_ids = (
            list(self.images_by_id) if image_ids is None else list(image_ids)
        )
        if len(selected_ids) != len(set(selected_ids)):
            raise ValueError("selected image IDs must be unique")
        unknown_ids = set(selected_ids) - set(self.images_by_id)
        if unknown_ids:
            raise ValueError(f"unknown image IDs: {sorted(unknown_ids)}")
        self.image_ids = selected_ids

        self.annotations_by_image = {image_id: [] for image_id in selected_ids}
        for annotation in annotations:
            image_id = annotation["image_id"]
            if image_id not in self.images_by_id:
                raise ValueError(f"unknown annotation image ID: {image_id}")
            if image_id in self.annotations_by_image:
                self.annotations_by_image[image_id].append(annotation)

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        import cv2
        import numpy as np
        import torch

        image_id = self.image_ids[index]
        metadata = self.images_by_id[image_id]
        image_path = self.image_root / metadata["file_name"]
        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        source_height, source_width = image.shape[:2]
        if (
            source_width != metadata["width"]
            or source_height != metadata["height"]
        ):
            raise ValueError(
                f"Image dimensions do not match COCO metadata: {image_path}"
            )

        letterbox = letterbox_affine_matrix(
            source_width,
            source_height,
            self.image_width,
            self.image_height,
        )
        matrix = letterbox
        if self.augment:
            augmentation = random_affine_matrix(
                self.image_width,
                self.image_height,
            )
            matrix = compose_affine_matrices(augmentation, letterbox)

        transformed_image = warp_image(
            image,
            matrix,
            self.image_width,
            self.image_height,
        )
        image_array = np.ascontiguousarray(
            transformed_image.transpose(2, 0, 1),
            dtype=np.float32,
        )
        image_tensor = torch.from_numpy(image_array).div_(255.0)

        boxes = []
        labels = []
        crowd_flags = []
        for annotation in self.annotations_by_image[image_id]:
            box = transform_bbox_xywh(
                annotation["bbox"],
                matrix,
                self.image_width,
                self.image_height,
            )
            if box is None:
                continue
            boxes.append(box)
            labels.append(annotation["category_id"])
            crowd_flags.append(annotation.get("iscrowd", 0))

        box_tensor = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        label_tensor = torch.tensor(labels, dtype=torch.int64)
        area_tensor = box_tensor[:, 2] * box_tensor[:, 3]
        target = {
            "boxes": box_tensor,
            "labels": label_tensor,
            "image_id": torch.tensor(image_id, dtype=torch.int64),
            "area": area_tensor,
            "iscrowd": torch.tensor(crowd_flags, dtype=torch.int64),
            "size": torch.tensor(
                [self.image_height, self.image_width], dtype=torch.int64
            ),
        }
        return image_tensor, target


def detection_collate(batch):
    import torch

    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def create_data_loaders(
    coco_path="data/annotations/coco_clean.json",
    image_root=".",
    image_size=DEFAULT_IMAGE_SIZE,
    batch_size=8,
    val_fraction=0.2,
    seed=42,
    num_workers=0,
):
    """Create reproducible train/validation loaders split by image ID."""
    import torch
    from torch.utils.data import DataLoader

    if batch_size <= 0 or num_workers < 0:
        raise ValueError(
            "batch_size must be positive and num_workers non-negative"
        )
    set_seed(seed)

    with Path(coco_path).open(encoding="utf-8") as coco_file:
        coco = json.load(coco_file)
    image_ids = [image["id"] for image in coco["images"]]
    train_ids, validation_ids = split_image_ids(
        image_ids,
        val_fraction=val_fraction,
        seed=seed,
    )
    train_dataset = CocoDataset(
        coco_path,
        image_root=image_root,
        image_ids=train_ids,
        image_size=image_size,
        augment=True,
    )
    validation_dataset = CocoDataset(
        coco_path,
        image_root=image_root,
        image_ids=validation_ids,
        image_size=image_size,
        augment=False,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "collate_fn": detection_collate,
        "worker_init_fn": _seed_worker,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **loader_options,
    )
    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **loader_options,
    )
    return train_loader, validation_loader
