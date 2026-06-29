# Flower Prediction Kaggle

Image-classification project for Kaggle's **Petals to the Metal - Flower Classification on TPU** competition. The task is to classify 104 flower categories from TFRecord image data and generate a Kaggle-compatible `submission.csv`.

This repo is packaged as a finished portfolio project: source code, clean notebooks, reproducible commands, and small sample outputs are included. Large competition data and trained `.keras` checkpoints are intentionally excluded from Git.

## Highlights

- Built TensorFlow/Keras transfer-learning pipelines for MobileNetV2, EfficientNetB0/B3, and EfficientNetV2 variants.
- Added macro-F1 monitoring, class-balanced loss weights, focused rare-class fine-tuning, image-size experiments, and test-time augmentation.
- Implemented ensemble inference by averaging model probabilities.
- Added evaluation reports that identify weak classes, common confusions, per-class accuracy, macro F1, and weighted F1.
- Submitted through Kaggle's required notebook-output workflow for this code competition.

## Best Result

| Run | Validation macro F1 | Validation weighted F1 | Kaggle score |
| --- | ---: | ---: | ---: |
| EfficientNetB0 original + focused ensemble, weights `0.7,0.3`, TTA 5 | ~0.8667 | ~0.8724 | 0.85769 |

The Kaggle score was submitted from notebook version 3 of `mihiraja/flower-best-ensemble-submitter`.

## Repository Layout

```text
src/
  download_data.py        Download/link Kaggle competition data with kagglehub
  inspect_data.py         Print TFRecord/data inventory
  train_lightweight.py    Fast MobileNetV2 baseline
  train_improved.py       EfficientNet training, augmentation, weighting, TTA
  train_tpu.py            TPU-compatible training path
  evaluate_model.py       Validation metrics, class summaries, mistakes
  ensemble_models.py      Validation/test ensemble inference
  show_class_examples.py  Save class image grids for inspection

samples/
  sample_submission_head.csv          Example submission format
  model_results_summary.csv           Condensed experiment results
  validation_class_summary_sample.csv Weak/strong class examples
  common_mistakes_sample.csv          Confusion examples

Flower_Prediction_Colab_Clean.ipynb  Clean Colab workflow
Flower_Prediction_TPU_Clean.ipynb    Clean TPU workflow
flower_best_ensemble_submitter.ipynb Kaggle code-competition submitter
kernel-metadata.json                 Kaggle notebook metadata
```

## Setup

Create and activate an environment:

```bash
python3 -m venv flower
source flower/bin/activate
pip install -r requirements-ml.txt
```

Authenticate Kaggle:

1. Download `kaggle.json` from Kaggle account settings.
2. Save it to `~/.kaggle/kaggle.json`.
3. Run:

```bash
chmod 600 ~/.kaggle/kaggle.json
```

Download the competition files:

```bash
python src/download_data.py
python src/inspect_data.py
```

## Training

Fast local baseline:

```bash
python src/train_lightweight.py
```

Stronger EfficientNetB0 run:

```bash
python src/train_improved.py \
  --model-name efficientnetb0 \
  --image-size 224 \
  --head-epochs 3 \
  --fine-tune-epochs 8 \
  --class-weighting balanced \
  --class-weight-power 0.35
```

Focused fine-tuning for weak macro-F1 classes:

```bash
python src/train_improved.py \
  --model-name efficientnetb0 \
  --image-size 224 \
  --head-epochs 0 \
  --fine-tune-epochs 5 \
  --fine-tune-learning-rate 2e-7 \
  --class-weighting balanced \
  --class-weight-power 0.35 \
  --focus-classes 3,2,38,33,52,81,24,66 \
  --focus-weight 1.5 \
  --resume-from models/colab_best_efficientnetb0_focus.keras
```

## Evaluation

```bash
python src/evaluate_model.py \
  --model models/colab_best_efficientnetb0_focus.keras \
  --image-size 224 \
  --preprocess efficientnet \
  --save-details
```

This writes:

- per-example predictions
- mistakes
- per-class summaries
- classification report

## Ensemble Submission

```bash
python src/ensemble_models.py \
  --models models/colab_best_efficientnetb0.keras,models/colab_best_efficientnetb0_focus.keras \
  --weights 0.7,0.3 \
  --image-size 224 \
  --split test \
  --batch-size 32 \
  --tta 5 \
  --output-name ensemble_b0_focus_tta5_submission.csv
```

For this competition, direct CSV upload is rejected because the submission must be generated as a Kaggle notebook output. `flower_best_ensemble_submitter.ipynb` is a minimal Kaggle notebook that writes the validated CSV to `/kaggle/working/submission.csv`.

## Notes

The larger model was not always better. On this small 104-class dataset, EfficientNetB0 generalized well because pretrained ImageNet features did most of the work without overfitting. Aggressive color and geometry augmentation sometimes hurt because flower labels depend on color and fine petal structure. Gentle augmentation, class weighting, and model ensembling were more reliable than simply increasing model size or distortion strength.
