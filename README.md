# StegoVision-AI — Image Steganalysis Research Starter

A reproducible research scaffold for **binary image steganalysis**:
classify an image as `cover` (no embedded payload) or `stego` (generated with a
known, documented embedding method).

This is a research starter, not a certified forensic tool. A positive prediction
is not proof that a file contains hidden information. Models must be evaluated
on source-disjoint data and across processing conditions.

## Research scope (Phase 1)

- Image-only baseline, before adding audio/video.
- PyTorch 1-channel or 3-channel CNN baseline.
- Reproducible train/validation/test splits.
- Metrics: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix.
- Optional controlled robustness evaluation.
- Experiment configuration and CSV/JSON outputs.
- Dataset provenance and split-integrity checks.

## 1. Environment

Recommended: Linux, Python 3.10 or 3.11, 16 GB RAM. CPU is sufficient for a
small pilot; a CUDA-capable NVIDIA GPU is useful for larger experiments.

```bash
git clone https://github.com/eloualyd/stegnovesion-0.2.git
cd StegoVision-AI

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For a CUDA-enabled PyTorch installation, use the selector at
https://pytorch.org/get-started/locally/ and install the matching build.
The default requirements install a standard PyTorch package; verify CUDA with:

```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

## 2. Dataset layout

The loader expects images arranged by class:

```text
datasets/
└── image/
    ├── cover/
    │   ├── source_0001.png
    │   └── ...
    └── stego/
        ├── source_0001_stego.png
        └── ...
```

Use only datasets you are permitted to use. Keep original source files unchanged.
For each stego image, record its source cover, embedding family, payload/rate
(where available), image format, dimensions, and processing history in
`datasets/metadata.csv`.

**Important:** never split near-duplicate derivatives or frames from the same
original source across train/validation/test. This scaffold supports a
metadata `group_id` split; use the same `group_id` for a cover and every
derivative of that source.

Metadata CSV columns:

```csv
path,label,group_id,source_dataset,embedding_method,payload_rate,split
cover/source_0001.png,cover,source_0001,BOSSBase,,,, 
stego/source_0001_stego.png,stego,source_0001,BOSSBase,documented_method,0.2,
```

The `split` column is optional. If present, values must be `train`, `val`, or
`test`. If absent, the script generates group-disjoint splits.

## 3. Configure

Edit `configs/default.yaml`. Set `data.root` to your dataset directory and
review the image channel count, image size, batch size and training parameters.

For classical spatial-domain steganalysis, resizing and lossy recompression can
destroy or alter subtle artifacts. Therefore the default pipeline **does not
resize, recompress, or apply generic augmentations**. Images in a batch must
have compatible dimensions. If your benchmark contains varying dimensions,
design and document a modality-appropriate preprocessing protocol instead of
silently resizing.

## 4. Run

Inspect the dataset:

```bash
python -m src.data.inspect --config configs/default.yaml
```

Create source-disjoint splits (writes `datasets/splits.csv`):

```bash
python -m src.data.make_splits --config configs/default.yaml
```

Train:

```bash
python -m src.training.train --config configs/default.yaml
```

Evaluate the best validation checkpoint on the held-out test split:

```bash
python -m src.evaluation.evaluate --config configs/default.yaml --split test
```

Outputs are written to `outputs/<experiment_name>/`.

## 5. Experimental protocol

1. Establish a simple baseline and record exact dataset/version/checksums.
2. Split by `group_id`, not by individual image.
3. Keep the test set untouched until model selection is complete.
4. Run at least 3 seeds and report mean and standard deviation.
5. Report class balance and confusion matrix, not accuracy alone.
6. Evaluate cross-source generalization separately (train on one source, test on
   a distinct source where labels and acquisition protocols are compatible).
7. Run robustness experiments as separate, clearly labelled evaluations.
8. Compare against an appropriate classical baseline before claiming improvement.
9. Do not interpret Grad-CAM/SHAP maps as proof of steganographic content.
10. Document false positives, false negatives, limitations and uncertainty.

## 6. Security and research limitations

- This project detects patterns learned from labelled benchmark data; it does
  not decrypt or extract arbitrary hidden payloads.
- A classifier may learn camera, format, resizing, compression or dataset
  artifacts instead of steganographic changes.
- A high score on one dataset does not establish real-world forensic reliability.
- Do not upload sensitive or private images to external services.
- Preserve provenance and chain-of-custody information when conducting forensic
  research.

## 7. Project layout

```text
configs/                 Experiment configuration
datasets/                Local datasets (not included)
docs/                    Research protocol and dataset notes
notebooks/               Exploratory analysis
src/data/                Dataset inspection and source-disjoint splitting
src/models/              CNN baseline
src/training/            Training loop and checkpointing
src/evaluation/          Metrics and test evaluation
src/utils/               Configuration, reproducibility, logging
tests/                   Basic tests
outputs/                 Generated checkpoints and reports (not committed)
```

## 8. Roadmap

- [x] Project scaffold and reproducible configuration
- [x] Image folder dataset and group-disjoint split support
- [x] CNN baseline, training and evaluation
- [x] Metrics and experiment outputs
- [ ] Add a validated classical steganalysis baseline
- [ ] Add calibrated probabilities and confidence intervals
- [ ] Add Grad-CAM / Integrated Gradients
- [ ] Add cross-dataset evaluation
- [ ] Add carefully controlled robustness tests
- [ ] Only after image validation: separate audio and video branches

## Citation

Cite the original dataset papers and embedding-method papers for every dataset
used. Follow each dataset's license and terms of use.
# stegnovesion
# stegnovesion-0.2
## 9. docker image

``cmd
docker run -d --name stegovision-full -p 8000:8000 eloualyd/stegnovesion-0.2:v-0.2-full #you can find the train data here
``
