# US-TJU TBME experiment code

This repository contains the code for the eight TBME ablation settings:
baseline, AWL, AGM, AGM+AWL, TSSD, AWL+TSSD, AGM+TSSD, and AGM+AWL+TSSD.
Each group has an independent `train.py` and `configs/config.yaml`. The
`dataset/` directory, pretrained weights, checkpoints and training outputs
are not included.

## Data layout

Place the frozen v3 dataset at `dataset/` beside the eight `code_*` folders.
Each config expects `../dataset/splits_trainval_test_seed2026_v3` relative
to its `code_*` working directory. Check that CSV image and mask paths resolve
before training. The independent test split must remain sealed during fivefold
training and model selection.

## Fivefold training

Use Python 3.10 and a CUDA PyTorch environment with the dependencies imported
by the code. From a group directory, run for example:

```bash
cd code_baseline
python -u train.py --config configs/config.yaml --fold 1
```

Repeat folds 1–5 for each group. Keep outputs separate by group and fold.
The training script writes fold validation metrics; these are not independent
test results. Select the strategy using trainval folds, refit on complete
trainval, then evaluate independent test once. The final refit/test workflow
is not yet present in this code release and must be added before reporting
test results.

## Provenance

The source is copied from the local Linux RTX 5090 TBME training workspace.
Only the two dataset paths in each active config were changed to portable
relative paths. No trained weights, patient images or result files are included.
