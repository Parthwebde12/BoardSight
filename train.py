"""CenterNet-lite model, losses, and training workflows."""

import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import (
    DEFAULT_IMAGE_SIZE,
    CocoDataset,
    create_data_loaders,
    detection_collate,
    set_seed,
)

OUTPUT_STRIDE = 4
DEFAULT_OVERFIT_COUNT = 8
DEFAULT_OVERFIT_EPOCHS = 500
DEFAULT_OVERFIT_LOSS = 0.1
DEFAULT_FULL_EPOCHS = 100


class ResidualBlock(nn.Module):
    """Two-convolution residual block with an optional projected shortcut."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride == 1 and in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, inputs):
        residual = self.shortcut(inputs)
        outputs = F.relu(self.bn1(self.conv1(inputs)), inplace=True)
        outputs = self.bn2(self.conv2(outputs))
        return F.relu(outputs + residual, inplace=True)


class CenterNetLite(nn.Module):
    """Custom residual detector with stride-four CenterNet-style heads."""

    def __init__(self, num_classes, base_channels=32):
        super().__init__()
        if num_classes <= 0 or base_channels <= 0:
            raise ValueError("num_classes and base_channels must be positive")

        self.stem = nn.Sequential(
            nn.Conv2d(
                3,
                base_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            ResidualBlock(base_channels, base_channels),
            ResidualBlock(base_channels, base_channels),
        )
        self.down2 = ResidualBlock(base_channels, base_channels * 2, stride=2)
        self.stage2 = nn.Sequential(
            ResidualBlock(base_channels * 2, base_channels * 2),
            ResidualBlock(base_channels * 2, base_channels * 2),
        )
        self.down3 = ResidualBlock(
            base_channels * 2, base_channels * 4, stride=2
        )
        self.stage3 = nn.Sequential(
            ResidualBlock(base_channels * 4, base_channels * 4),
            ResidualBlock(base_channels * 4, base_channels * 4),
        )
        self.up_projection = nn.Conv2d(
            base_channels * 4, base_channels * 2, kernel_size=1
        )
        self.fusion = ResidualBlock(base_channels * 2, base_channels * 2)

        self.heatmap_head = self._make_head(base_channels * 2, num_classes)
        self.size_head = self._make_head(base_channels * 2, 2)
        self.offset_head = self._make_head(base_channels * 2, 2)
        nn.init.constant_(self.heatmap_head[-1].bias, -2.19)

    @staticmethod
    def _make_head(in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
        )

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(
                "images must have shape [batch, 3, height, width]"
            )
        if (
            images.shape[-2] % OUTPUT_STRIDE
            or images.shape[-1] % OUTPUT_STRIDE
        ):
            raise ValueError("image height and width must be divisible by 4")

        features = self.stage1(self.stem(images))
        stride_four = self.stage2(self.down2(features))
        deep = self.stage3(self.down3(stride_four))
        upsampled = F.interpolate(
            self.up_projection(deep),
            size=stride_four.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        fused = self.fusion(stride_four + upsampled)
        return {
            "heatmap": self.heatmap_head(fused),
            "size": F.softplus(self.size_head(fused)),
            "offset": self.offset_head(fused),
        }


def _draw_center_gaussian(heatmap, center_x, center_y, radius):
    diameter = 2 * radius + 1
    sigma = diameter / 6
    height, width = heatmap.shape
    left = min(center_x, radius)
    right = min(width - center_x - 1, radius)
    top = min(center_y, radius)
    bottom = min(height - center_y - 1, radius)

    x_values = torch.arange(
        -left, right + 1, dtype=heatmap.dtype, device=heatmap.device
    )
    y_values = torch.arange(
        -top, bottom + 1, dtype=heatmap.dtype, device=heatmap.device
    )
    gaussian = torch.exp(
        -(x_values.unsqueeze(0).square() + y_values.unsqueeze(1).square())
        / (2 * sigma**2)
    )
    heatmap_slice = heatmap[
        center_y - top : center_y + bottom + 1,
        center_x - left : center_x + right + 1,
    ]
    heatmap_slice.copy_(torch.maximum(heatmap_slice, gaussian))


def encode_targets(
    targets,
    category_ids,
    input_size=DEFAULT_IMAGE_SIZE,
    output_stride=OUTPUT_STRIDE,
):
    """Encode COCO boxes as center heatmaps and regression targets."""
    if not targets:
        raise ValueError("targets must contain at least one image")
    if not category_ids or len(set(category_ids)) != len(category_ids):
        raise ValueError("category_ids must be non-empty and unique")
    if any(not isinstance(value, int) or value <= 0 for value in category_ids):
        raise ValueError("category IDs must be positive integers")
    if output_stride <= 0:
        raise ValueError("output_stride must be positive")

    input_width, input_height = input_size
    if (
        input_width <= 0
        or input_height <= 0
        or input_width % output_stride
        or input_height % output_stride
    ):
        raise ValueError(
            "input dimensions must be positive multiples of stride"
        )

    output_width = input_width // output_stride
    output_height = input_height // output_stride
    device = targets[0]["boxes"].device
    heatmap = torch.zeros(
        len(targets),
        len(category_ids),
        output_height,
        output_width,
        dtype=torch.float32,
        device=device,
    )
    size = torch.zeros(
        len(targets),
        2,
        output_height,
        output_width,
        dtype=torch.float32,
        device=device,
    )
    offset = torch.zeros_like(size)
    reg_mask = torch.zeros(
        len(targets),
        1,
        output_height,
        output_width,
        dtype=torch.float32,
        device=device,
    )
    category_to_channel = {
        category_id: index for index, category_id in enumerate(category_ids)
    }

    for batch_index, target in enumerate(targets):
        boxes = target["boxes"]
        labels = target["labels"]
        if boxes.ndim != 2 or boxes.shape[-1] != 4:
            raise ValueError("target boxes must have shape [N, 4]")
        if labels.ndim != 1 or len(labels) != len(boxes):
            raise ValueError("target labels must have shape [N]")

        for box, label_tensor in zip(boxes, labels):
            category_id = int(label_tensor.item())
            if category_id not in category_to_channel:
                raise ValueError(f"unknown category ID: {category_id}")
            x, y, box_width, box_height = (
                float(value) for value in box.tolist()
            )
            if (
                not all(
                    math.isfinite(value)
                    for value in (x, y, box_width, box_height)
                )
                or x < 0
                or y < 0
                or box_width <= 0
                or box_height <= 0
                or x + box_width > input_width + 1e-4
                or y + box_height > input_height + 1e-4
            ):
                raise ValueError("COCO box is invalid or outside input bounds")

            center_x = (x + box_width / 2) / output_stride
            center_y = (y + box_height / 2) / output_stride
            grid_x = min(int(center_x), output_width - 1)
            grid_y = min(int(center_y), output_height - 1)
            channel = category_to_channel[category_id]
            grid_box_width = box_width / output_stride
            grid_box_height = box_height / output_stride
            radius = max(
                1,
                min(
                    4,
                    int(min(grid_box_width, grid_box_height) / 6),
                ),
            )
            _draw_center_gaussian(
                heatmap[batch_index, channel],
                grid_x,
                grid_y,
                radius,
            )

            # Multiple centers in one cell cannot share size/offset targets.
            if reg_mask[batch_index, 0, grid_y, grid_x] > 0:
                continue
            size[batch_index, :, grid_y, grid_x] = torch.tensor(
                [grid_box_width, grid_box_height],
                dtype=torch.float32,
                device=device,
            )
            offset[batch_index, :, grid_y, grid_x] = torch.tensor(
                [center_x - grid_x, center_y - grid_y],
                dtype=torch.float32,
                device=device,
            )
            reg_mask[batch_index, 0, grid_y, grid_x] = 1.0

    return {
        "heatmap": heatmap,
        "size": size,
        "offset": offset,
        "reg_mask": reg_mask,
    }


class CenterNetLoss(nn.Module):
    """CenterNet-style focal heatmap loss and masked L1 regression losses."""

    def __init__(self, size_weight=0.1, offset_weight=1.0):
        super().__init__()
        if size_weight < 0 or offset_weight < 0:
            raise ValueError("loss weights cannot be negative")
        self.size_weight = size_weight
        self.offset_weight = offset_weight

    @staticmethod
    def _masked_l1(prediction, target, mask):
        expanded_mask = mask.expand_as(prediction)
        denominator = expanded_mask.sum().clamp(min=1.0)
        error = torch.abs(prediction - target) * expanded_mask
        return error.sum() / denominator

    def forward(self, predictions, targets):
        heatmap_logits = predictions["heatmap"]
        heatmap_target = targets["heatmap"]
        if heatmap_logits.shape != heatmap_target.shape:
            raise ValueError("predicted and target heatmap shapes must match")

        probability = heatmap_logits.sigmoid().clamp(1e-6, 1 - 1e-6)
        positive = heatmap_target.eq(1).to(probability.dtype)
        negative = heatmap_target.lt(1).to(probability.dtype)
        negative_weight = (1 - heatmap_target).pow(4)
        positive_loss = (
            torch.log(probability) * (1 - probability).pow(2) * positive
        )
        negative_loss = (
            torch.log(1 - probability)
            * probability.pow(2)
            * negative_weight
            * negative
        )
        positive_count = positive.sum().clamp(min=1.0)
        heatmap_loss = (
            -(positive_loss.sum() + negative_loss.sum()) / positive_count
        )

        size_loss = self._masked_l1(
            predictions["size"], targets["size"], targets["reg_mask"]
        )
        offset_loss = self._masked_l1(
            predictions["offset"], targets["offset"], targets["reg_mask"]
        )
        total_loss = (
            heatmap_loss
            + self.size_weight * size_loss
            + self.offset_weight * offset_loss
        )
        return {
            "total": total_loss,
            "heatmap": heatmap_loss,
            "size": size_loss,
            "offset": offset_loss,
        }


def select_overfit_image_ids(coco, count=DEFAULT_OVERFIT_COUNT, seed=42):
    """Choose a repeatable set of annotated image IDs for the smoke overfit."""
    if count <= 0:
        raise ValueError("count must be positive")
    images = coco.get("images")
    annotations = coco.get("annotations")
    if not isinstance(images, list) or not isinstance(annotations, list):
        raise ValueError("COCO data must include image and annotation lists")

    image_ids = {image["id"] for image in images}
    annotated_ids = {
        annotation["image_id"]
        for annotation in annotations
        if annotation["image_id"] in image_ids
    }
    candidates = sorted(annotated_ids)
    if len(candidates) < count:
        raise ValueError(
            f"need {count} annotated images; found {len(candidates)}"
        )
    random.Random(seed).shuffle(candidates)
    return sorted(candidates[:count])


def run_overfit(args):
    """Overfit eight unaugmented images and save the best weights."""
    if args.epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0:
        raise ValueError(
            "epochs, batch_size, and learning_rate must be positive"
        )
    if args.target_loss <= 0:
        raise ValueError("target_loss must be positive")

    set_seed(args.seed)
    coco_path = Path(args.annotations)
    with coco_path.open(encoding="utf-8") as coco_file:
        coco = json.load(coco_file)
    category_ids = [
        category["id"]
        for category in sorted(coco["categories"], key=lambda item: item["id"])
    ]
    image_ids = select_overfit_image_ids(
        coco,
        count=DEFAULT_OVERFIT_COUNT,
        seed=args.seed,
    )
    dataset = CocoDataset(
        coco_path,
        image_root=args.image_root,
        image_ids=image_ids,
        image_size=DEFAULT_IMAGE_SIZE,
        augment=False,
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=min(args.batch_size, len(dataset)),
        shuffle=True,
        collate_fn=detection_collate,
        generator=generator,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"Training on {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA is unavailable; running the overfit check on CPU.")
    print(f"Overfit image IDs: {image_ids}")

    model = CenterNetLite(num_classes=len(category_ids)).to(device)
    criterion = CenterNetLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    checkpoint_path = Path(args.output)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = {"total": 0.0, "heatmap": 0.0, "size": 0.0, "offset": 0.0}
        batch_count = 0
        for images, batch_targets in loader:
            images = images.to(device)
            batch_targets = [
                {
                    key: value.to(device) if torch.is_tensor(value) else value
                    for key, value in target.items()
                }
                for target in batch_targets
            ]
            encoded = encode_targets(
                batch_targets,
                category_ids,
                input_size=DEFAULT_IMAGE_SIZE,
            )

            optimizer.zero_grad()
            predictions = model(images)
            losses = criterion(predictions, encoded)
            losses["total"].backward()
            optimizer.step()

            for name, loss in losses.items():
                totals[name] += float(loss.detach().item())
            batch_count += 1

        means = {name: value / batch_count for name, value in totals.items()}
        if means["total"] < best_loss:
            best_loss = means["total"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "category_ids": category_ids,
                    "image_ids": image_ids,
                    "epoch": epoch,
                    "loss": best_loss,
                },
                checkpoint_path,
            )

        if epoch == 1 or epoch % 10 == 0 or means["total"] <= args.target_loss:
            print(
                f"epoch={epoch} total={means['total']:.4f} "
                f"heatmap={means['heatmap']:.4f} "
                f"size={means['size']:.4f} offset={means['offset']:.4f}"
            )
        if means["total"] <= args.target_loss:
            print(f"Eight-image overfit check passed; saved {checkpoint_path}")
            return True

    print(
        f"Eight-image overfit check did not reach {args.target_loss:.4f}; "
        f"best loss={best_loss:.4f}. Best weights: {checkpoint_path}"
    )
    return False


def _box_iou(left, right):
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
        left_width * left_height + right_width * right_height - intersection
    )
    return intersection / union if union > 0 else 0.0


def _classwise_nms(detections, iou_threshold):
    kept = []
    category_ids = {detection["category_id"] for detection in detections}
    for category_id in category_ids:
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
                if _box_iou(best["bbox"], candidate["bbox"]) <= iou_threshold
            ]
    return sorted(kept, key=lambda detection: detection["score"], reverse=True)


def decode_detections(
    predictions,
    category_ids,
    image_size=DEFAULT_IMAGE_SIZE,
    top_k=100,
    score_threshold=0.05,
    nms_iou_threshold=0.5,
):
    """Decode heatmap peaks and regression heads into COCO xywh detections."""
    if not category_ids or top_k <= 0:
        raise ValueError(
            "category_ids and top_k must be non-empty and positive"
        )
    if not 0 <= score_threshold <= 1 or not 0 <= nms_iou_threshold <= 1:
        raise ValueError("score and NMS thresholds must be between 0 and 1")

    heatmap = predictions["heatmap"].sigmoid()
    peaks = heatmap.eq(
        F.max_pool2d(heatmap, kernel_size=3, stride=1, padding=1)
    )
    heatmap = heatmap * peaks
    batch_size, class_count, output_height, output_width = heatmap.shape
    if class_count != len(category_ids):
        raise ValueError("heatmap class count must match category_ids")
    image_width, image_height = image_size
    decoded_batch = []

    for batch_index in range(batch_size):
        scores, flat_indices = (
            heatmap[batch_index]
            .reshape(-1)
            .topk(min(top_k, class_count * output_height * output_width))
        )
        detections = []
        for score, flat_index in zip(scores, flat_indices):
            confidence = float(score.item())
            if confidence < score_threshold:
                continue
            index = int(flat_index.item())
            category_channel = index // (output_height * output_width)
            position = index % (output_height * output_width)
            grid_y, grid_x = divmod(position, output_width)
            center_offset_x, center_offset_y = (
                float(value)
                for value in predictions["offset"][
                    batch_index, :, grid_y, grid_x
                ].tolist()
            )
            box_width, box_height = (
                float(value)
                for value in predictions["size"][
                    batch_index, :, grid_y, grid_x
                ].tolist()
            )
            center_x = (grid_x + center_offset_x) * OUTPUT_STRIDE
            center_y = (grid_y + center_offset_y) * OUTPUT_STRIDE
            x_min = max(0.0, center_x - box_width * OUTPUT_STRIDE / 2)
            y_min = max(0.0, center_y - box_height * OUTPUT_STRIDE / 2)
            x_max = min(
                float(image_width),
                center_x + box_width * OUTPUT_STRIDE / 2,
            )
            y_max = min(
                float(image_height),
                center_y + box_height * OUTPUT_STRIDE / 2,
            )
            if x_max <= x_min or y_max <= y_min:
                continue
            detections.append(
                {
                    "category_id": category_ids[category_channel],
                    "bbox": [
                        x_min,
                        y_min,
                        x_max - x_min,
                        y_max - y_min,
                    ],
                    "score": confidence,
                }
            )
        decoded_batch.append(_classwise_nms(detections, nms_iou_threshold))
    return decoded_batch


def calculate_map50(predictions, targets, category_ids, iou_threshold=0.5):
    """Calculate mean AP at IoU 0.5 using per-class 101-point interpolation."""
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be between 0 and 1")

    ground_truth = {}
    ground_truth_counts = {category_id: 0 for category_id in category_ids}
    for target in targets:
        image_id = int(target["image_id"].item())
        boxes = target["boxes"].detach().cpu().tolist()
        labels = target["labels"].detach().cpu().tolist()
        for bbox, category_id in zip(boxes, labels):
            key = (image_id, int(category_id))
            ground_truth.setdefault(key, []).append(bbox)
            ground_truth_counts[int(category_id)] += 1

    average_precisions = []
    for category_id in category_ids:
        positive_count = ground_truth_counts[category_id]
        if positive_count == 0:
            continue
        class_predictions = sorted(
            (
                prediction
                for prediction in predictions
                if prediction["category_id"] == category_id
            ),
            key=lambda prediction: prediction["score"],
            reverse=True,
        )
        matched = {}
        true_positives = []
        false_positives = []
        for prediction in class_predictions:
            key = (prediction["image_id"], category_id)
            candidates = ground_truth.get(key, [])
            best_index = -1
            best_iou = 0.0
            for index, bbox in enumerate(candidates):
                overlap = _box_iou(prediction["bbox"], bbox)
                if overlap > best_iou:
                    best_iou = overlap
                    best_index = index
            if (
                best_index >= 0
                and best_iou >= iou_threshold
                and best_index not in matched.get(key, set())
            ):
                matched.setdefault(key, set()).add(best_index)
                true_positives.append(1.0)
                false_positives.append(0.0)
            else:
                true_positives.append(0.0)
                false_positives.append(1.0)

        if not class_predictions:
            average_precisions.append(0.0)
            continue

        cumulative_true = []
        cumulative_false = []
        true_total = 0.0
        false_total = 0.0
        for true_positive, false_positive in zip(
            true_positives, false_positives
        ):
            true_total += true_positive
            false_total += false_positive
            cumulative_true.append(true_total)
            cumulative_false.append(false_total)

        recalls = [value / positive_count for value in cumulative_true]
        precisions = [
            true_value / (true_value + false_value)
            for true_value, false_value in zip(
                cumulative_true, cumulative_false
            )
        ]
        precision_envelope = list(precisions)
        for index in range(len(precision_envelope) - 2, -1, -1):
            precision_envelope[index] = max(
                precision_envelope[index],
                precision_envelope[index + 1],
            )
        average_precision = (
            sum(
                max(
                    (
                        precision_envelope[index]
                        for index, recall in enumerate(recalls)
                        if recall >= threshold
                    ),
                    default=0.0,
                )
                for threshold in (step / 100 for step in range(101))
            )
            / 101
        )
        average_precisions.append(average_precision)

    if not average_precisions:
        return 0.0
    return sum(average_precisions) / len(average_precisions)


def _move_targets_to_device(batch_targets, device):
    return [
        {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in target.items()
        }
        for target in batch_targets
    ]


def _mean_loss_components(totals, batch_count):
    if batch_count == 0:
        raise ValueError("cannot calculate losses for an empty loader")
    return {name: value / batch_count for name, value in totals.items()}


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    category_ids,
    device,
):
    model.train()
    totals = {"total": 0.0, "heatmap": 0.0, "size": 0.0, "offset": 0.0}
    batch_count = 0
    sample_for_logging = None

    for images, batch_targets in loader:
        images = images.to(device)
        batch_targets = _move_targets_to_device(batch_targets, device)
        encoded = encode_targets(batch_targets, category_ids)
        optimizer.zero_grad()
        predictions = model(images)
        losses = criterion(predictions, encoded)
        losses["total"].backward()
        optimizer.step()

        for name, loss in losses.items():
            totals[name] += float(loss.detach().item())
        batch_count += 1
        if sample_for_logging is None:
            sample_for_logging = (
                images[0].detach().cpu(),
                batch_targets[0],
            )

    return _mean_loss_components(totals, batch_count), sample_for_logging


def validate_one_epoch(
    model,
    loader,
    criterion,
    category_ids,
    device,
    score_threshold=0.05,
):
    model.eval()
    totals = {"total": 0.0, "heatmap": 0.0, "size": 0.0, "offset": 0.0}
    batch_count = 0
    detections = []
    all_targets = []
    with torch.no_grad():
        for images, batch_targets in loader:
            images = images.to(device)
            batch_targets = _move_targets_to_device(batch_targets, device)
            encoded = encode_targets(batch_targets, category_ids)
            predictions = model(images)
            losses = criterion(predictions, encoded)
            for name, loss in losses.items():
                totals[name] += float(loss.item())
            batch_count += 1

            decoded = decode_detections(
                predictions,
                category_ids,
                score_threshold=score_threshold,
            )
            for target, image_detections in zip(batch_targets, decoded):
                image_id = int(target["image_id"].item())
                for detection in image_detections:
                    detections.append({**detection, "image_id": image_id})
                all_targets.append(target)

    mean_losses = _mean_loss_components(totals, batch_count)
    map50 = calculate_map50(detections, all_targets, category_ids)
    return mean_losses, map50


def _render_training_sample(image_tensor, target, category_names):
    import numpy as np
    from PIL import Image, ImageDraw

    image_array = (
        image_tensor.clamp(0, 1).mul(255).byte().permute(1, 2, 0).numpy()
    )
    image = Image.fromarray(np.ascontiguousarray(image_array), mode="RGB")
    draw = ImageDraw.Draw(image)
    boxes = target["boxes"].detach().cpu().tolist()
    labels = target["labels"].detach().cpu().tolist()
    for box, category_id in zip(boxes, labels):
        x, y, width, height = box
        draw.rectangle(
            (x, y, x + width, y + height),
            outline="red",
            width=2,
        )
        draw.text(
            (x, max(0, y - 14)),
            category_names[category_id],
            fill="red",
        )
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)


def run_full_training(args):
    """Train and validate the detector, logging metrics and checkpoints."""
    if (
        args.epochs <= 0
        or args.batch_size <= 0
        or args.learning_rate <= 0
        or args.patience <= 0
        or args.scheduler_patience < 0
        or args.num_workers < 0
    ):
        raise ValueError("training counts, rates, and patience must be valid")

    from torch.utils.tensorboard import SummaryWriter

    set_seed(args.seed)
    coco_path = Path(args.annotations)
    with coco_path.open(encoding="utf-8") as coco_file:
        coco = json.load(coco_file)
    categories = sorted(coco["categories"], key=lambda item: item["id"])
    category_ids = [category["id"] for category in categories]
    category_names = {
        category["id"]: category["name"] for category in categories
    }

    train_loader, validation_loader = create_data_loaders(
        coco_path=coco_path,
        image_root=args.image_root,
        batch_size=args.batch_size,
        val_fraction=args.val_fraction,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"Training on {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA is unavailable; full training is running on CPU.")

    model = CenterNetLite(num_classes=len(category_ids)).to(device)
    criterion = CenterNetLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=args.scheduler_patience,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    checkpoint_path = output_dir / "best.pt"
    writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))
    best_map50 = -1.0
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    try:
        with metrics_path.open("w", encoding="utf-8") as metrics_file:
            for epoch in range(1, args.epochs + 1):
                train_losses, sample = train_one_epoch(
                    model,
                    train_loader,
                    optimizer,
                    criterion,
                    category_ids,
                    device,
                )
                val_losses, map50 = validate_one_epoch(
                    model,
                    validation_loader,
                    criterion,
                    category_ids,
                    device,
                    score_threshold=args.score_threshold,
                )
                scheduler.step(val_losses["total"])
                learning_rate = optimizer.param_groups[0]["lr"]

                metrics = {
                    "epoch": epoch,
                    "train_loss": train_losses["total"],
                    "val_loss": val_losses["total"],
                    "mAP50": map50,
                    "lr": learning_rate,
                    "train_heatmap_loss": train_losses["heatmap"],
                    "train_size_loss": train_losses["size"],
                    "train_offset_loss": train_losses["offset"],
                    "val_heatmap_loss": val_losses["heatmap"],
                    "val_size_loss": val_losses["size"],
                    "val_offset_loss": val_losses["offset"],
                }
                metrics_file.write(json.dumps(metrics) + "\n")
                metrics_file.flush()

                writer.add_scalar("loss/train", train_losses["total"], epoch)
                writer.add_scalar(
                    "loss/validation",
                    val_losses["total"],
                    epoch,
                )
                writer.add_scalar("mAP50/validation", map50, epoch)
                writer.add_scalar("learning_rate", learning_rate, epoch)
                for component in ("heatmap", "size", "offset"):
                    writer.add_scalar(
                        f"loss/train_{component}",
                        train_losses[component],
                        epoch,
                    )
                    writer.add_scalar(
                        f"loss/validation_{component}",
                        val_losses[component],
                        epoch,
                    )
                if sample is not None:
                    sample_image = _render_training_sample(
                        sample[0],
                        sample[1],
                        category_names,
                    )
                    writer.add_image(
                        "augmented/training_sample",
                        sample_image,
                        epoch,
                    )

                print(
                    f"epoch={epoch} train_loss={train_losses['total']:.4f} "
                    f"val_loss={val_losses['total']:.4f} "
                    f"mAP50={map50:.4f} lr={learning_rate:.6g}"
                )

                improved_val_loss = val_losses["total"] < best_val_loss
                if map50 > best_map50 or (
                    map50 == best_map50 and improved_val_loss
                ):
                    best_map50 = map50
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "category_ids": category_ids,
                            "epoch": epoch,
                            "val_loss": val_losses["total"],
                            "mAP50": map50,
                        },
                        checkpoint_path,
                    )

                if improved_val_loss:
                    best_val_loss = val_losses["total"]
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                if epochs_without_improvement >= args.patience:
                    print(
                        "Early stopping: validation loss did not improve "
                        f"for {args.patience} epochs."
                    )
                    break
    finally:
        writer.close()

    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Metrics: {metrics_path}")
    print(f"TensorBoard logs: {output_dir / 'tensorboard'}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train the detector or run its eight-image overfit check."
    )
    run_mode = parser.add_mutually_exclusive_group(required=True)
    run_mode.add_argument(
        "--overfit-8",
        action="store_true",
        help="Train on eight unaugmented images as the first model gate.",
    )
    run_mode.add_argument(
        "--full-train",
        action="store_true",
        help="Run the full train/validation loop.",
    )
    parser.add_argument(
        "--annotations",
        default="data/annotations/coco_clean.json",
        help="Path to the validated COCO JSON file.",
    )
    parser.add_argument(
        "--image-root",
        default=".",
        help="Directory used to resolve COCO file_name values.",
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_OVERFIT_COUNT,
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--target-loss",
        type=float,
        default=DEFAULT_OVERFIT_LOSS,
    )
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--scheduler-patience", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--score-threshold", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        default="runs/exp1/overfit8_best.pt",
        help="Path for the best eight-image diagnostic checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/exp1",
        help="Directory for best.pt, metrics.jsonl, and TensorBoard logs.",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.epochs is None:
        args.epochs = (
            DEFAULT_OVERFIT_EPOCHS if args.overfit_8 else DEFAULT_FULL_EPOCHS
        )
    if args.overfit_8:
        if not run_overfit(args):
            raise SystemExit(1)
    else:
        if not 0 < args.val_fraction < 1:
            parser.error("--val-fraction must be between 0 and 1")
        if not 0 <= args.score_threshold <= 1:
            parser.error("--score-threshold must be between 0 and 1")
        run_full_training(args)


if __name__ == "__main__":
    main()
