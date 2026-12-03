import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from llm_auditor import (
    SemanticRetriever,
    answer_question,
    build_corpus_documents,
    class_balance,
    create_groq_client,
    dispatch_tool,
    find_small_boxes,
    load_metrics,
    training_trend,
)


def sample_coco():
    return {
        "images": [
            {
                "id": 1,
                "file_name": "board-1.jpg",
                "width": 100,
                "height": 80,
            },
            {
                "id": 2,
                "file_name": "board-2.jpg",
                "width": 50,
                "height": 40,
            },
        ],
        "categories": [
            {"id": 1, "name": "resistor"},
            {"id": 2, "name": "capacitor"},
            {"id": 3, "name": "connector"},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 10, 5, 4],
                "area": 20,
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 1,
                "bbox": [20, 10, 20, 10],
                "area": 200,
            },
            {
                "id": 3,
                "image_id": 2,
                "category_id": 2,
                "bbox": [1, 1, 2, 2],
                "area": 4,
            },
        ],
    }


def sample_metrics():
    return [
        {
            "epoch": 1,
            "train_loss": 8.0,
            "val_loss": 9.0,
            "mAP50": 0.1,
            "lr": 0.001,
        },
        {
            "epoch": 2,
            "train_loss": 6.0,
            "val_loss": 7.0,
            "mAP50": 0.4,
            "lr": 0.001,
        },
        {
            "epoch": 3,
            "train_loss": 5.0,
            "val_loss": 8.0,
            "mAP50": 0.3,
            "lr": 0.0005,
        },
    ]


class FakeRetriever:
    def search(self, query, top_k=5):
        return [{"id": "dataset:summary", "content": "Fixture evidence."}]


class FakeCompletions:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


class FakeEmbeddingList(list):
    def tolist(self):
        return list(self)


class FakeCollection:
    def __init__(self):
        self.documents = []
        self.metadatas = []
        self.ids = []

    def add(self, ids, documents, metadatas, embeddings):
        self.ids = ids
        self.documents = documents
        self.metadatas = metadatas

    def count(self):
        return len(self.documents)

    def query(self, query_embeddings, n_results, include):
        return {
            "documents": [self.documents[:n_results]],
            "metadatas": [self.metadatas[:n_results]],
        }


class FakeVectorClient:
    def __init__(self):
        self.collection = FakeCollection()

    def create_collection(self, name, metadata):
        return self.collection


class AuditorToolTests(unittest.TestCase):
    def test_class_balance_includes_empty_classes_and_percentages(self):
        result = class_balance(sample_coco())

        self.assertEqual(result["total_annotations"], 3)
        self.assertEqual(
            result["classes"],
            [
                {
                    "category_id": 1,
                    "category": "resistor",
                    "count": 2,
                    "percentage": 66.67,
                },
                {
                    "category_id": 2,
                    "category": "capacitor",
                    "count": 1,
                    "percentage": 33.33,
                },
                {
                    "category_id": 3,
                    "category": "connector",
                    "count": 0,
                    "percentage": 0.0,
                },
            ],
        )

    def test_find_small_boxes_uses_bbox_area_and_reports_image_context(self):
        result = find_small_boxes(sample_coco(), max_area=25)

        self.assertEqual(result["count"], 2)
        self.assertEqual(
            [
                (box["annotation_id"], box["image"], box["area"])
                for box in result["boxes"]
            ],
            [(3, "board-2.jpg", 4.0), (1, "board-1.jpg", 20.0)],
        )

    def test_training_trend_reports_best_map_and_loss_epochs(self):
        result = training_trend(sample_metrics())

        self.assertEqual(result["epoch_count"], 3)
        self.assertEqual(result["best_mAP50"]["epoch"], 2)
        self.assertEqual(result["best_mAP50"]["value"], 0.4)
        self.assertEqual(result["lowest_val_loss"]["epoch"], 2)
        self.assertEqual(result["first_epoch"], 1)
        self.assertEqual(result["last_epoch"], 3)

    def test_small_box_threshold_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "max_area"):
            find_small_boxes(sample_coco(), max_area=0)

    def test_training_trend_rejects_empty_metrics(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            training_trend([])

    def test_build_corpus_documents_creates_stable_semantic_sources(self):
        coco = sample_coco()
        metrics = sample_metrics()

        documents = build_corpus_documents(coco, metrics)
        repeated = build_corpus_documents(coco, metrics)

        self.assertEqual(
            [document["id"] for document in documents],
            [document["id"] for document in repeated],
        )
        self.assertEqual(
            [document["metadata"]["source_type"] for document in documents],
            [
                "dataset",
                "category",
                "category",
                "category",
                "image",
                "image",
                "epoch",
                "epoch",
                "epoch",
            ],
        )
        self.assertIn("epoch 2", documents[-2]["content"])

    def test_semantic_retriever_indexes_and_returns_source_ids(self):
        vector_client = FakeVectorClient()
        chromadb = ModuleType("chromadb")
        chromadb.Client = lambda: vector_client
        sentence_transformers = ModuleType("sentence_transformers")

        class FakeEncoder:
            def __init__(self, model_name):
                self.model_name = model_name

            def encode(self, texts, normalize_embeddings):
                return FakeEmbeddingList([[0.1, 0.2] for _ in texts])

        sentence_transformers.SentenceTransformer = FakeEncoder
        fake_modules = {
            "chromadb": chromadb,
            "sentence_transformers": sentence_transformers,
        }
        documents = build_corpus_documents(sample_coco(), sample_metrics())

        with patch.dict(sys.modules, fake_modules):
            retriever = SemanticRetriever(documents, "test-encoder")
            result = retriever.search("resistor category count", top_k=2)

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["id"], "dataset:summary")
        self.assertEqual(len(vector_client.collection.ids), len(documents))

    def test_load_metrics_reports_malformed_jsonl_line(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "metrics.jsonl"
            path.write_text(
                json.dumps(sample_metrics()[0]) + "\n{bad json\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, r":2:"):
                load_metrics(path)

    def test_dispatch_tool_rejects_unexpected_arguments(self):
        with self.assertRaisesRegex(ValueError, "unexpected"):
            dispatch_tool(
                "find_small_boxes",
                {"max_area": 25, "shell": "not allowed"},
                sample_coco(),
                sample_metrics(),
            )

    def test_groq_client_requires_api_key_without_importing_sdk(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY"):
                create_groq_client()

    def test_answer_question_executes_allowlisted_tool_and_returns_sources(
        self,
    ):
        tool_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    message=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                id="tool-call-1",
                                function=SimpleNamespace(
                                    name="class_balance",
                                    arguments="{}",
                                ),
                            )
                        ],
                    ),
                )
            ]
        )
        final_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content="Resistors are most common [dataset:summary].",
                        tool_calls=None,
                    ),
                )
            ]
        )
        completions = FakeCompletions([tool_response, final_response])
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

        result = answer_question(
            "Which class has the most annotations?",
            sample_coco(),
            sample_metrics(),
            FakeRetriever(),
            client,
        )

        self.assertEqual(
            result["tool_calls"],
            ["class_balance"],
        )
        self.assertEqual(result["sources"], ["dataset:summary"])
        self.assertEqual(len(completions.calls), 2)
        tool_result = completions.calls[1]["messages"][-1]
        self.assertEqual(tool_result["role"], "tool")
        self.assertIn("total_annotations", tool_result["content"])

    def test_answer_question_returns_tool_validation_errors_to_model(self):
        tool_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    message=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                id="tool-call-1",
                                function=SimpleNamespace(
                                    name="class_balance",
                                    arguments='{"unexpected": true}',
                                ),
                            )
                        ],
                    ),
                )
            ]
        )
        final_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content="The tool request was invalid.",
                        tool_calls=None,
                    ),
                )
            ]
        )
        completions = FakeCompletions([tool_response, final_response])
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

        answer_question(
            "Count annotations by class.",
            sample_coco(),
            sample_metrics(),
            FakeRetriever(),
            client,
        )

        tool_result = completions.calls[1]["messages"][-1]
        self.assertIn("takes no arguments", tool_result["content"])

    def test_answer_question_surfaces_truncated_model_response(self):
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="length",
                    message=SimpleNamespace(
                        content="partial",
                        tool_calls=None,
                        refusal=None,
                    ),
                )
            ]
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions([response]))
        )

        with self.assertRaisesRegex(RuntimeError, "truncated"):
            answer_question(
                "Summarize training.",
                sample_coco(),
                sample_metrics(),
                FakeRetriever(),
                client,
            )


if __name__ == "__main__":
    unittest.main()
