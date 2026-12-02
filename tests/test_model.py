import importlib.util
import unittest

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None

if TORCH_AVAILABLE:
    import torch

    from train import (
        CenterNetLite,
        CenterNetLoss,
        calculate_map50,
        decode_detections,
        encode_targets,
        select_overfit_image_ids,
    )


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required for model tests")
class DetectorTests(unittest.TestCase):
    def test_detector_returns_stride_four_heads(self):
        model = CenterNetLite(num_classes=3, base_channels=16)

        outputs = model(torch.rand(2, 3, 512, 512))

        self.assertEqual(outputs["heatmap"].shape, (2, 3, 128, 128))
        self.assertEqual(outputs["size"].shape, (2, 2, 128, 128))
        self.assertEqual(outputs["offset"].shape, (2, 2, 128, 128))

    def test_target_encoding_maps_coco_xywh_to_center_grid(self):
        targets = [
            {
                "boxes": torch.tensor([[40.0, 80.0, 20.0, 12.0]]),
                "labels": torch.tensor([2]),
            }
        ]

        encoded = encode_targets(
            targets,
            category_ids=[1, 2],
            input_size=(512, 512),
        )

        self.assertEqual(encoded["heatmap"].shape, (1, 2, 128, 128))
        self.assertEqual(encoded["heatmap"][0, 1, 21, 12].item(), 1.0)
        self.assertEqual(encoded["size"][0, :, 21, 12].tolist(), [5.0, 3.0])
        self.assertEqual(encoded["offset"][0, :, 21, 12].tolist(), [0.5, 0.5])
        self.assertEqual(encoded["reg_mask"].sum().item(), 1.0)

    def test_empty_targets_have_finite_differentiable_loss(self):
        predictions = {
            "heatmap": torch.zeros(1, 2, 8, 8, requires_grad=True),
            "size": torch.ones(1, 2, 8, 8, requires_grad=True),
            "offset": torch.zeros(1, 2, 8, 8, requires_grad=True),
        }
        encoded = {
            "heatmap": torch.zeros(1, 2, 8, 8),
            "size": torch.zeros(1, 2, 8, 8),
            "offset": torch.zeros(1, 2, 8, 8),
            "reg_mask": torch.zeros(1, 1, 8, 8),
        }

        losses = CenterNetLoss()(predictions, encoded)

        self.assertTrue(torch.isfinite(losses["total"]))
        self.assertEqual(losses["size"].item(), 0.0)
        self.assertEqual(losses["offset"].item(), 0.0)
        losses["total"].backward()
        self.assertIsNotNone(predictions["heatmap"].grad)

    def test_overfit_selection_is_repeatable_and_uses_annotated_images(self):
        coco = {
            "images": [{"id": image_id} for image_id in range(1, 11)],
            "annotations": [
                {"image_id": image_id} for image_id in range(1, 10)
            ],
        }

        first = select_overfit_image_ids(coco, count=8, seed=12)
        second = select_overfit_image_ids(coco, count=8, seed=12)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 8)
        self.assertTrue(set(first).issubset(set(range(1, 10))))

    def test_decode_detections_restores_absolute_coco_boxes(self):
        heatmap = torch.full((1, 1, 4, 4), -20.0)
        heatmap[0, 0, 2, 3] = 10.0
        sizes = torch.ones(1, 2, 4, 4)
        sizes[0, :, 2, 3] = torch.tensor([2.0, 1.0])
        offsets = torch.zeros(1, 2, 4, 4)
        offsets[0, :, 2, 3] = torch.tensor([0.5, 0.25])

        decoded = decode_detections(
            {
                "heatmap": heatmap,
                "size": sizes,
                "offset": offsets,
            },
            category_ids=[7],
            image_size=(16, 16),
            top_k=1,
        )

        self.assertEqual(decoded[0][0]["category_id"], 7)
        for actual, expected in zip(
            decoded[0][0]["bbox"], [10.0, 7.0, 8.0, 4.0]
        ):
            self.assertAlmostEqual(actual, expected)

    def test_map50_is_one_for_a_perfect_single_box_prediction(self):
        predictions = [
            {
                "image_id": 1,
                "category_id": 1,
                "bbox": [10.0, 10.0, 20.0, 20.0],
                "score": 0.9,
            }
        ]
        targets = [
            {
                "image_id": torch.tensor(1),
                "boxes": torch.tensor([[10.0, 10.0, 20.0, 20.0]]),
                "labels": torch.tensor([1]),
            }
        ]

        self.assertAlmostEqual(
            calculate_map50(predictions, targets, category_ids=[1]),
            1.0,
        )
        self.assertEqual(
            calculate_map50([], targets, category_ids=[1]),
            0.0,
        )

    def test_map50_penalizes_a_higher_scoring_false_positive(self):
        predictions = [
            {
                "image_id": 1,
                "category_id": 1,
                "bbox": [40.0, 40.0, 10.0, 10.0],
                "score": 0.9,
            },
            {
                "image_id": 1,
                "category_id": 1,
                "bbox": [10.0, 10.0, 20.0, 20.0],
                "score": 0.8,
            },
        ]
        targets = [
            {
                "image_id": torch.tensor(1),
                "boxes": torch.tensor([[10.0, 10.0, 20.0, 20.0]]),
                "labels": torch.tensor([1]),
            }
        ]

        map50 = calculate_map50(predictions, targets, category_ids=[1])

        self.assertGreater(map50, 0.0)
        self.assertLess(map50, 1.0)


if __name__ == "__main__":
    unittest.main()
