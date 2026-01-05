# Image Classification with TensorFlow/Keras (CIFAR-10)

## Problem statement
Train a production-style image classifier on CIFAR-10 with a clean training/evaluation pipeline, reproducible splits, and a switchable architecture that supports both a custom CNN and transfer learning.

## Project highlights
- Deterministic train/val/test split with explicit random seeds.
- Unified preprocessing and augmentation pipeline for fair model comparison.
- Custom CNN with BatchNorm, Dropout, and L2 regularization.
- Transfer learning with MobileNetV2 (default) and optional ResNet50.
- Logging-first scripts, reusable modules, and resume-ready results summary.

## Architecture
### Preprocessing (shared)
- Resize to target input size.
- Random flip, rotation, and zoom (training only).
- Rescale to [0, 1] and normalize with a train-set adapted Normalization layer.

### Custom CNN (from scratch)
- 3 convolutional blocks with BatchNorm + ReLU.
- Max pooling and Dropout after each block.
- Global average pooling + dense head.

### Transfer learning (MobileNetV2/ResNet50)
- ImageNet weights, optional fine-tuning.
- Global average pooling + dropout classifier head.

## Training process
- EarlyStopping, ModelCheckpoint, and CSVLogger callbacks.
- Hyperparameter tuning option (learning rate and batch size) via a small grid search.
- Metadata saved alongside model artifacts for easy reproducibility.

## Results (template)
Use this section as a resume-ready summary after you run training.

```
Model              Acc   Precision   Recall
Custom CNN         0.xx  0.xx        0.xx
MobileNetV2        0.xx  0.xx        0.xx
ResNet50 (opt)     0.xx  0.xx        0.xx
```

Short summary example:
"Built a deterministic CIFAR-10 pipeline with data augmentation, a custom CNN, and MobileNetV2 transfer learning. Achieved XX% accuracy with transfer learning and improved generalization via augmentation + dropout."

## How to run
### 1) Install dependencies (CPU default)
```
pip install -r requirements.txt
```

### 2) Train
Custom CNN:
```
python train.py --model custom --epochs 20
```

MobileNetV2 (transfer learning):
```
python train.py --model mobilenet --epochs 10
```

Optional ResNet50:
```
python train.py --model resnet --epochs 10
```

Hyperparameter tuning (quick grid):
```
python train.py --model custom --tune --tune-epochs 3
```

### 3) Evaluate
```
python evaluate.py --model-path outputs/<run_dir>/best_model.keras
```

Compare multiple models:
```
python evaluate.py --model-path outputs/run1/best_model.keras outputs/run2/best_model.keras
```

### 4) Inference
```
python inference.py --model-path outputs/<run_dir>/best_model.keras --image path/to/image.jpg
```

## GPU/TPU hints
- Local CUDA: install the GPU-enabled TensorFlow build and verify with `tf.config.list_physical_devices('GPU')`.
- Colab: switch runtime to GPU/TPU, then `pip install -r requirements.txt`.
- CPU is the default path in this repo and requires no extra steps.

## Notes on limited data scenarios
- Data augmentation + dropout reduce overfitting.
- L2 regularization improves generalization.
- Transfer learning improves accuracy when data is limited by reusing ImageNet features.

## Outputs
Training creates:
- `best_model.keras` and `final_model.keras`
- `training_log.csv`
- `class_names.json` and `hparams.json`

Evaluation creates:
- `confusion_matrix.png`
- `misclassified.png`
- `metrics.json`
