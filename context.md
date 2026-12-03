# BoardSight Project Handoff

## Project structure

```text
TraceAudit/
├── Agent.md
├── README.md
├── context.md
├── collect_and_annotate.py
├── dataset.py
├── llm_auditor.py
├── train.py
├── scripts/
│   └── kaggle_setup.sh
├── tests/
│   ├── test_coco_schema.py
│   ├── test_geometry.py
│   ├── test_model.py
│   └── test_tools.py
├── data/                 # generated/attached COCO dataset; git-ignored
└── runs/                 # checkpoints and metrics; git-ignored
```

- `Agent.md` is the project requirements and build-order guide. The user
  changed its LLM provider decision from Claude to Groq because Claude API
  usage is not free for this project.
- `collect_and_annotate.py` collects licensed board images, labels components
  with Grounding DINO, writes COCO JSON/license metadata, and validates COCO.
- `dataset.py` loads COCO images and boxes, applies letterbox/affine transforms,
  splits by image ID, and builds PyTorch DataLoaders. It ignores EXIF
  orientation on OpenCV reads so pixels match COCO box coordinates.
- `train.py` contains the CenterNet-lite model/losses, 8-image overfit gate,
  detection decoding, mAP50, and full training loop/checkpoint/logging.
- `llm_auditor.py` loads COCO and metrics, builds semantic RAG chunks using
  sentence-transformers/ChromaDB, exposes three local read-only tools, and
  calls a Groq-hosted model with a bounded native function-call loop.
- `scripts/kaggle_setup.sh` checks the Kaggle GPU environment and installs
  missing collector, training, Groq, and RAG packages.
- The tests cover COCO schema, geometry/dataset behavior, detector behavior,
  and auditor tools/tool-call handling.
- `README.md` documents setup, collection, training, and auditor usage.

## Data and training status

- The Kaggle Dataset is mounted at
  `/kaggle/input/datasets/parthwakodikar/traceaudit1/boardsight`.
  Its COCO file is `data/annotations/coco_clean.json`. It has 150 images and
  697 annotations; all image paths were checked in Kaggle.
- Category counts: integrated circuit 164, capacitor 169, connector 206,
  resistor 158.
- The user reported that the 8-image overfit gate passed.
- The local, git-ignored `runs/exp2/` contains `best.pt`, `metrics.jsonl`, and
  TensorBoard events. The metrics contain 80 epochs: best mAP50 is 0.08364 at
  epoch 53; lowest validation loss is 6.4281 at epoch 20; final mAP50 is
  0.04258. Detector quality is still low and needs investigation.
- Earlier Kaggle outputs disappeared when `/kaggle/working` reset. The local
  `runs/exp2/` files are currently available; do not assume future Kaggle
  outputs persist after a session reset.

## Auditor work status

- `llm_auditor.py` currently provides COCO/JSONL loaders, class balance,
  small-box and training-trend tools, semantic chunk creation, in-memory
  Chroma retrieval, Groq client setup, a bounded tool-calling loop, and two
  demo questions.
- `tests/test_tools.py` covers deterministic tools, stable corpus source IDs,
  malformed JSONL, argument validation, tool loop success/error, and
  truncated model responses.
- Local auditor tests do not require Groq/Chroma/embedding packages. Live RAG
  and Groq API calls have not yet been run; those packages are not installed
  in the local Python environment. Run setup in Kaggle and provide
  `GROQ_API_KEY` through Kaggle Secrets for an end-to-end demo.
- Real local COCO data is not present in this checkout, but `runs/exp2/metrics.jsonl`
  is. The metrics loader/trend tool was run against the real 80-epoch file.

## Remaining work

1. Run the full local test suite, compilation, Black, Flake8, and shell syntax
   check after the auditor changes.
2. Verify Groq/RAG dependencies and live tool-calling in Kaggle; save the two
   demo answers and citations.
3. Investigate low mAP50 and review predictions/annotations before claiming
   detector training is complete.
4. Pin the full project requirements after the Kaggle auditor run, update
   README with real demo/training results, and do a fresh-clone check.

Training outputs in Kaggle are written under `/kaggle/working/runs/exp1`.
The local run currently inspected is `runs/exp2/metrics.jsonl`.
