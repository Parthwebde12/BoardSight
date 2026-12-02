import copy
import unittest

from collect_and_annotate import (
    build_parser,
    classwise_nms,
    is_free_license,
    main,
    normalized_cxcywh_to_coco_bbox,
    validate_coco,
)


def valid_coco():
    return {
        "images": [
            {"id": 1, "file_name": "image.jpg", "width": 100, "height": 80}
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 20, 30, 20],
                "area": 600,
                "iscrowd": 0,
            }
        ],
        "categories": [{"id": 1, "name": "resistor"}],
    }


class CocoSchemaTests(unittest.TestCase):
    def test_validate_accepts_valid_dataset(self):
        validate_coco(valid_coco())

    def test_validate_rejects_duplicate_ids(self):
        coco = valid_coco()
        coco["annotations"].append(copy.deepcopy(coco["annotations"][0]))

        with self.assertRaisesRegex(ValueError, "duplicate annotation id"):
            validate_coco(coco)

    def test_validate_rejects_missing_image_reference(self):
        coco = valid_coco()
        coco["annotations"][0]["image_id"] = 99

        with self.assertRaisesRegex(ValueError, "unknown image_id"):
            validate_coco(coco)

    def test_validate_rejects_malformed_image_reference(self):
        coco = valid_coco()
        coco["annotations"][0]["image_id"] = [99]

        with self.assertRaisesRegex(ValueError, "annotation image_id"):
            validate_coco(coco)

    def test_validate_rejects_unknown_category_reference(self):
        coco = valid_coco()
        coco["annotations"][0]["category_id"] = 99

        with self.assertRaisesRegex(ValueError, "unknown category_id"):
            validate_coco(coco)

    def test_validate_rejects_bbox_outside_image(self):
        coco = valid_coco()
        coco["annotations"][0]["bbox"] = [90, 20, 30, 20]

        with self.assertRaisesRegex(ValueError, "outside image bounds"):
            validate_coco(coco)

    def test_validate_rejects_area_mismatch(self):
        coco = valid_coco()
        coco["annotations"][0]["area"] = 10

        with self.assertRaisesRegex(ValueError, "area"):
            validate_coco(coco)

    def test_validate_requires_iscrowd(self):
        coco = valid_coco()
        del coco["annotations"][0]["iscrowd"]

        with self.assertRaisesRegex(ValueError, "iscrowd"):
            validate_coco(coco)

    def test_normalized_cxcywh_converts_to_absolute_coco_xywh(self):
        bbox = normalized_cxcywh_to_coco_bbox(
            (0.5, 0.5, 0.2, 0.4), image_width=200, image_height=100
        )

        self.assertEqual(bbox, [80.0, 30.0, 40.0, 40.0])

    def test_normalized_cxcywh_clips_to_image_bounds(self):
        bbox = normalized_cxcywh_to_coco_bbox(
            (0.05, 0.5, 0.2, 0.2), image_width=100, image_height=100
        )

        for actual, expected in zip(bbox, [0.0, 40.0, 15.0, 20.0]):
            self.assertAlmostEqual(actual, expected)

    def test_normalized_cxcywh_rejects_invalid_dimensions(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            normalized_cxcywh_to_coco_bbox(
                (0.5, 0.5, 0.2, 0.2), image_width=0, image_height=100
            )

    def test_classwise_nms_suppresses_overlap_only_within_class(self):
        detections = [
            {"category_id": 1, "bbox": [0, 0, 20, 20], "score": 0.9},
            {"category_id": 1, "bbox": [1, 1, 20, 20], "score": 0.8},
            {"category_id": 2, "bbox": [1, 1, 20, 20], "score": 0.7},
        ]

        kept = classwise_nms(detections, iou_threshold=0.5)

        self.assertEqual(kept, [detections[0], detections[2]])

    def test_free_license_filter_excludes_restrictive_licenses(self):
        self.assertTrue(is_free_license("CC BY-SA 4.0"))
        self.assertTrue(is_free_license("CC0 1.0"))
        self.assertTrue(is_free_license("Public domain"))
        self.assertFalse(is_free_license("CC BY-NC 4.0"))
        self.assertFalse(is_free_license("CC BY-ND 4.0"))

    def test_default_sample_size_remains_twenty(self):
        self.assertEqual(build_parser().parse_args([]).limit, 20)

    def test_sample_size_cannot_exceed_150(self):
        with self.assertRaisesRegex(SystemExit, "between 1 and 150"):
            main(["--limit", "151"])


if __name__ == "__main__":
    unittest.main()
