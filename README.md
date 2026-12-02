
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
the scraper and labeling dependencies, Chromium, and Chromium's Linux system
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

Save generated datasets and training outputs under `/kaggle/working/`; they
are excluded from Git. Add future API keys through **Add-ons > Secrets** in
Kaggle. Never put keys in source files or commit them.
