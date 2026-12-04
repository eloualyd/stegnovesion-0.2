# Research protocol

## Research objective
Evaluate whether deep-learning models can detect labelled steganographic
modifications in images, and how performance changes across sources and
controlled media transformations.

## Experimental units and labels
- `cover`: source image without the experimental payload.
- `stego`: corresponding image processed using a documented, authorized
  steganography benchmark or dataset protocol.
- Keep the cover/stego pair under the same `group_id`.
- Record embedding family and payload rate when supplied by the dataset.

## Split protocol
Use source-disjoint train/validation/test partitions. Do not allow a source
image, crop, recompressed derivative, or near-duplicate into multiple splits.
Keep an external dataset for cross-source testing where possible.

## Baselines
1. Majority-class baseline.
2. Classical feature-based baseline appropriate to the selected benchmark.
3. Small CNN implemented in this repository.

## Primary metrics
F1, balanced accuracy, precision, recall, ROC-AUC, PR-AUC, MCC and false
positive rate. Report class counts and confidence intervals.

## Robustness
Evaluate transformations separately and record exact parameters. Do not mix
transformed copies across partitions. Distinguish transformations applied
before embedding from transformations applied after embedding.

## Explainability
Use explanations as hypotheses about model behavior. Test their stability
across seeds and datasets; do not present heatmaps as proof of hidden payloads.

## Reproducibility checklist
- Dataset name, version, license, source URL and checksum.
- Python and library versions.
- Config file and random seed.
- Split manifest and group IDs.
- Training hardware and duration.
- Model checkpoint and evaluation predictions.
- All exclusions and failed experiments.
