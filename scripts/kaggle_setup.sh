#!/usr/bin/env bash
set -euo pipefail

if ! command -v python >/dev/null 2>&1; then
    echo "Python was not found. Run this script in a Kaggle notebook environment." >&2
    exit 1
fi

python - <<'PY'
import sys

if sys.version_info < (3, 10):
    print("Python 3.10 or newer is required.", file=sys.stderr)
    raise SystemExit(1)

try:
    import torch
except ImportError:
    print("PyTorch is not installed in this environment.", file=sys.stderr)
    raise SystemExit(1)

if not torch.cuda.is_available():
    print(
        "No CUDA GPU is available. Enable a GPU accelerator in Kaggle settings "
        "and restart the notebook.",
        file=sys.stderr,
    )
    raise SystemExit(1)

print(f"Python: {sys.version.split()[0]}")
print(f"PyTorch: {torch.__version__}")
print(f"GPU available: {torch.cuda.get_device_name(0)}")
PY

python -m pip install playwright transformers Pillow ImageHash
if ! python -c "import cv2" >/dev/null 2>&1; then
    python -m pip install opencv-python-headless
fi
if ! python -c "from torch.utils.tensorboard import SummaryWriter" >/dev/null 2>&1; then
    python -m pip install tensorboard
fi
if ! python -c "import groq" >/dev/null 2>&1; then
    python -m pip install groq
fi
if ! python -c "import sentence_transformers" >/dev/null 2>&1; then
    python -m pip install sentence-transformers
fi
if ! python -c "import chromadb" >/dev/null 2>&1; then
    python -m pip install chromadb
fi
python -m playwright install --with-deps chromium
