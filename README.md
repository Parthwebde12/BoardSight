
# BoardSight

BoardSight is a circuit-board image pipeline that collects images, labels
components, trains a detector, and audits the dataset and training metrics.
The first collection stage is limited to a 20-image sample so the labels can
be reviewed before collecting a larger dataset.

## Kaggle setup

All GPU work runs in Kaggle. Before starting:

1. Use a phone-verified Kaggle account.
2. Create a notebook and turn **Internet** on in the notebook settings.
3. Turn on a **GPU accelerator** (T4 or P100).
4. Clone this repository into `/kaggle/working/boardsight`.
5. In a notebook cell, change to the repository directory and run:

   ```bash
   %cd /kaggle/working/boardsight
   !bash scripts/kaggle_setup.sh
   ```

The setup script checks Python 3.10 or newer, PyTorch, and CUDA, then installs
the exact versions in `requirements.txt`, Chromium, and Chromium's Linux system
libraries. It prints the Python and PyTorch versions and GPU name before
installing packages. If it reports that no CUDA GPU is available, enable a GPU
accelerator and restart the notebook.

## Collect and review the sample

Run the reviewed 20-image sample in a Kaggle notebook cell:

```bash
!python collect_and_annotate.py --limit 20
```

The script searches Wikimedia Commons, keeps freely licensed images with a
short side of at least 800 pixels, records attribution in `data/licenses.csv`,
and removes near-duplicates. It uses Grounding DINO to label integrated
circuits, capacitors, connectors, and resistors.

Review the drawn boxes in `data/preview/` before collecting more images.
Validated COCO output is written to `data/annotations/coco_clean.json`;
`data/annotations/coco_raw.json` is retained for comparison. The script refuses
to collect more than 150 images and defaults to 20. Once the sample labels look
good, run the 150-image collection:

```bash
!python collect_and_annotate.py --limit 150
```

Thresholds can be adjusted with `--box-threshold` and `--text-threshold`.

## Load and inspect the dataset

After `coco_clean.json` has passed validation, create train and validation
loaders in a notebook cell:

```python
from dataset import create_data_loaders

train_loader, validation_loader = create_data_loaders()
images, targets = next(iter(train_loader))
print(images.shape, targets[0]["boxes"])
```

Images are RGB tensors normalized to `[0, 1]`; targets contain absolute COCO
`xywh` boxes and category IDs. Splitting is by image ID, and training images
receive affine augmentation. Inspect an augmented sample before training:

```python
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

image = images[0].permute(1, 2, 0).numpy()
figure, axis = plt.subplots()
axis.imshow(image)
for x, y, width, height in targets[0]["boxes"].tolist():
    axis.add_patch(
        Rectangle((x, y), width, height, fill=False, edgecolor="red")
    )
plt.show()
```

## Detector architecture

The detector is a custom CenterNet-lite network, not a pretrained backbone.
A 3x3 stride-2 stem feeds three residual stages with 32, 64, and 128 channels.
Each residual block uses two 3x3 convolutions and a skip connection, helping
gradients flow through the compact network. The stride-8 features are projected
with a 1x1 convolution, upsampled, and fused with stride-4 features to retain
small-component detail without processing every head at full image resolution.
Three output heads predict per-class center heatmaps, box sizes, and center
offsets at stride 4.

## First model check

The initial detector check trains the custom residual CNN on eight
unaugmented images. Run it in Kaggle from the repository directory:

```bash
!python train.py --overfit-8
```

The check stops when the total loss reaches `0.1`, or reports its best loss
after 500 epochs. The best diagnostic weights are saved to
`runs/exp1/overfit8_best.pt`. This is only an overfit check; full training,
validation metrics, and TensorBoard logging are handled separately.

After the eight-image check passes, run the full training loop:

```bash
!python train.py --full-train --epochs 100 --batch-size 8 --patience 10
```

Training splits by image ID, validates each epoch, and logs mAP50, losses, and
learning rate. It saves the best checkpoint to `runs/exp1/best.pt`, per-epoch
metrics to `runs/exp1/metrics.jsonl`, and TensorBoard events under
`runs/exp1/tensorboard/`. Early stopping monitors validation loss.

Run the local checks from the repository root with:

```bash
python -m pytest -q
python -m black --check .
python -m flake8
```

## Recorded training result

The recorded 80-epoch run in `runs/exp2/metrics.jsonl` reached a best mAP50 of
`0.08364` at epoch 53. Its lowest validation loss was `6.4281` at epoch 20,
and its final mAP50 was `0.04258`. The assignment does not specify a minimum
mAP50, so report these results as observed rather than presenting them as a
quality threshold.

## Audit the dataset and training run

The auditor builds semantic retrieval chunks for the dataset summary, each
category, each image, and each training epoch. It combines retrieved evidence
with three read-only tools: `class_balance`, `find_small_boxes`, and
`training_trend`. Groq handles the natural-language question and local
function-calling loop; the API key is read from `GROQ_API_KEY`.

Add a Groq API key to Kaggle Secrets as `GROQ_API_KEY`, then expose it to the
notebook process without printing it:

```python
from kaggle_secrets import UserSecretsClient
import os

os.environ["GROQ_API_KEY"] = UserSecretsClient().get_secret("GROQ_API_KEY")
```

Run two example audit questions from the repository directory:

```bash
!python llm_auditor.py \
  --coco /kaggle/input/datasets/parthwakodikar/traceaudit1/boardsight/data/annotations/coco_clean.json \
  --metrics /kaggle/working/runs/exp2/metrics.jsonl \
  --demo
```

The metrics file must still exist in the active Kaggle session; `/kaggle/working`
is temporary. Set `GROQ_MODEL` to a model available to your Groq account.
Groq API quotas, model access, and pricing can change, so check the current
account limits before running live queries. Keep API keys in Kaggle Secrets,
never in source code.

The current Kaggle run loaded the COCO and metrics files and built the
retrieval index, but Groq rejected the configured model with `model_not_found`.
Because the account could not access that model, a successful live demo was
not completed. The code and automated tool-call tests are included, but this
README does not claim successful live answers or tool-call outputs.

### Illustrative offline tool examples

The figures below summarize the recorded COCO dataset and `exp2` metrics.
The questions and sample responses are illustrative text, not output from a
successful Groq call. These examples do not represent a live end-to-end demo.

**Scenario 1 — `class_balance`**

Question: Which component class appears most often?

Tool result: 697 annotations; integrated circuit 164 (23.53%), capacitor 169
(24.25%), connector 206 (29.56%), and resistor 158 (22.67%).

Illustrative response: Connectors are the most common class, with 206 of the
697 annotations (29.56%).

**Scenario 2 — `training_trend`**

Question: What were the best mAP50 and lowest validation loss?

Tool result: 80 epochs; best mAP50 `0.08364` at epoch 53; lowest validation
loss `6.4281` at epoch 20; final mAP50 `0.04258`.

Illustrative response: The best mAP50 was `0.08364` at epoch 53. The lowest
validation loss was `6.4281` at epoch 20. These are separate best-epoch
metrics, not a single checkpoint's combined result.

Save generated datasets and training outputs under `/kaggle/working/`; they
are excluded from Git. Add future API keys through **Add-ons > Secrets** in
Kaggle. Never put keys in source files or commit them.
