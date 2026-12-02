import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path

from dataset import (
    CocoDataset,
    compose_affine_matrices,
    letterbox_affine_matrix,
    random_affine_matrix,
    split_image_ids,
    transform_bbox_xywh,
    transform_mask,
)


class GeometryTests(unittest.TestCase):
    def assert_box_almost_equal(self, actual, expected):
        self.assertIsNotNone(actual)
        for actual_value, expected_value in zip(actual, expected):
            self.assertAlmostEqual(actual_value, expected_value)

    def test_identity_transform_preserves_box(self):
        matrix = ((1, 0, 0), (0, 1, 0))

        bbox = transform_bbox_xywh([10, 20, 30, 40], matrix, 100, 100)

        self.assertEqual(bbox, [10, 20, 30, 40])

    def test_ninety_degree_rotation_transforms_all_box_corners(self):
        matrix = ((0, -1, 10), (1, 0, 0))

        bbox = transform_bbox_xywh([1, 2, 3, 4], matrix, 10, 10)

        self.assertEqual(bbox, [4, 1, 4, 3])

    def test_affine_round_trip_restores_box(self):
        rotation = ((0, -1, 10), (1, 0, 0))
        inverse = ((0, 1, 0), (-1, 0, 10))
        round_trip = compose_affine_matrices(inverse, rotation)

        bbox = transform_bbox_xywh([1, 2, 3, 4], round_trip, 10, 10)

        self.assert_box_almost_equal(bbox, [1, 2, 3, 4])

    def test_transform_clips_box_and_drops_mostly_outside_boxes(self):
        visible = transform_bbox_xywh(
            [0, 0, 20, 20], ((1, 0, -10), (0, 1, 0)), 100, 100
        )
        mostly_outside = transform_bbox_xywh(
            [0, 0, 20, 20], ((1, 0, -11), (0, 1, 0)), 100, 100
        )

        self.assertEqual(visible, [0, 0, 10, 20])
        self.assertIsNone(mostly_outside)

    def test_letterbox_matrix_scales_and_pads_boxes(self):
        matrix = letterbox_affine_matrix(400, 200, 512, 512)

        bbox = transform_bbox_xywh([10, 20, 30, 40], matrix, 512, 512)

        self.assert_box_almost_equal(bbox, [12.8, 153.6, 38.4, 51.2])

    def test_random_affine_matrix_is_reproducible_from_seeded_rng(self):
        first = random_affine_matrix(512, 512, rng=random.Random(42))
        second = random_affine_matrix(512, 512, rng=random.Random(42))

        self.assertEqual(first, second)

    def test_dataset_keeps_annotations_grouped_by_image_id(self):
        coco = {
            "images": [
                {"id": 1, "file_name": "one.jpg", "width": 100, "height": 80},
                {"id": 2, "file_name": "two.jpg", "width": 100, "height": 80},
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [1, 2, 3, 4],
                    "area": 12,
                    "iscrowd": 0,
                },
                {
                    "id": 2,
                    "image_id": 2,
                    "category_id": 1,
                    "bbox": [5, 6, 7, 8],
                    "area": 56,
                    "iscrowd": 0,
                },
            ],
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            coco_path = Path(temporary_directory) / "coco.json"
            coco_path.write_text(json.dumps(coco), encoding="utf-8")
            dataset = CocoDataset(coco_path, image_ids=[2])

        self.assertEqual(len(dataset), 1)
        self.assertEqual(dataset.annotations_by_image[2][0]["id"], 2)

    @unittest.skipUnless(
        importlib.util.find_spec("cv2") and importlib.util.find_spec("torch"),
        "OpenCV and PyTorch are required to load dataset images",
    )
    def test_dataset_preserves_coco_dimensions_for_exif_oriented_jpeg(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_path = root / "oriented.jpg"
            image = Image.new("RGB", (40, 20), color="white")
            exif = image.getexif()
            exif[274] = 8
            image.save(image_path, exif=exif)

            coco = {
                "images": [
                    {
                        "id": 1,
                        "file_name": image_path.name,
                        "width": 40,
                        "height": 20,
                    }
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [2, 3, 10, 5],
                        "area": 50,
                        "iscrowd": 0,
                    }
                ],
            }
            coco_path = root / "coco.json"
            coco_path.write_text(json.dumps(coco), encoding="utf-8")
            dataset = CocoDataset(
                coco_path,
                image_root=root,
                image_size=(40, 40),
                augment=False,
            )

            image_tensor, target = dataset[0]

        self.assertEqual(tuple(image_tensor.shape), (3, 40, 40))
        self.assertEqual(
            target["boxes"].tolist(),
            [[2.0, 13.0, 10.0, 5.0]],
        )

    def test_image_id_split_is_reproducible_and_disjoint(self):
        first_train, first_validation = split_image_ids(
            [1, 2, 3, 4, 5], val_fraction=0.2, seed=42
        )
        second_train, second_validation = split_image_ids(
            [1, 2, 3, 4, 5], val_fraction=0.2, seed=42
        )

        self.assertEqual(
            (first_train, first_validation),
            (second_train, second_validation),
        )
        self.assertFalse(set(first_train) & set(first_validation))
        self.assertEqual(
            set(first_train) | set(first_validation),
            {1, 2, 3, 4, 5},
        )

    @unittest.skipUnless(
        importlib.util.find_spec("cv2"),
        "OpenCV is required to exercise mask interpolation",
    )
    def test_mask_transform_uses_nearest_neighbor_values(self):
        import numpy as np

        mask = np.array([[0, 255], [255, 0]], dtype=np.uint8)
        transformed = transform_mask(mask, ((2, 0, 0), (0, 2, 0)), 4, 4)

        self.assertTrue(set(np.unique(transformed)).issubset({0, 255}))


if __name__ == "__main__":
    unittest.main()
