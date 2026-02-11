from pathlib import Path
import os


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
IMAGE_ROOT = DATA_DIR / "images" / "train"
TRAIN_LABELS_PATH = DATA_DIR / "image_labels_train.csv"
RESULTS_DIR = REPO_ROOT / "results" / "l2d_hierarchical_v3"

# Training configuration
BATCH_SIZE = 128
IMAGE_SIZE = 224
NUM_WORKERS = min(12, os.cpu_count() or 1)
LR = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS_STAGE1 = 100
EPOCHS_STAGE2 = 100
PATIENCE = 25
MIN_DELTA = 1e-4
MIN_POSITIVE_SAMPLES = 5

# Image normalization
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

METHODS = [
    "BR",
    "HLCP",
    "HLUP-from-scratch",
    "HLUP-finetune",
    "BR-finetune",
    "HLCP-continue",
    "BR-continue",
    "MCLoss",
    "MCLoss-finetune",
    "MCLoss-continue",
    "HFocal",
    "HFocal-finetune",
    "HFocal-continue",
]

# HFocal hyperparameters
FOCAL_GAMMA = 2.0
FOCAL_BETA = 0.9
FOCAL_ALPHA_INIT = 0.5
FOCAL_EPS = 1e-7

TAXONOMY = {
    "ROOT": None,
    "Abnormality": "ROOT",
    "Pulmonary abnormality": "Abnormality",
    "Pleural abnormality": "Abnormality",
    "Cardiac / vascular abnormality": "Abnormality",
    "Mediastinal abnormality": "Abnormality",
    "Musculoskeletal abnormality": "Abnormality",
    "Other abnormality": "Abnormality",
    "Parenchymal abnormality": "Pulmonary abnormality",
    "Nodule / mass": "Pulmonary abnormality",
    "Lung Opacity": "Parenchymal abnormality",
    "Atelectasis": "Parenchymal abnormality",
    "ILD": "Parenchymal abnormality",
    "Emphysema": "Parenchymal abnormality",
    "Lung cavity": "Parenchymal abnormality",
    "Lung cyst": "Parenchymal abnormality",
    "Consolidation": "Lung Opacity",
    "Infiltration": "Lung Opacity",
    "Edema": "Lung Opacity",
    "Pulmonary fibrosis": "ILD",
    "COPD": "Emphysema",
    "Pneumonia": "Consolidation",
    "Tuberculosis": "Consolidation",
    "Nodule/Mass": "Nodule / mass",
    "Lung tumor": "Nodule / mass",
    "Pleural effusion": "Pleural abnormality",
    "Pleural thickening": "Pleural abnormality",
    "Pneumothorax": "Pleural abnormality",
    "Cardiomegaly": "Cardiac / vascular abnormality",
    "Aortic enlargement": "Cardiac / vascular abnormality",
    "Enlarged PA": "Cardiac / vascular abnormality",
    "Mediastinal shift": "Mediastinal abnormality",
    "Rib fracture": "Musculoskeletal abnormality",
    "Clavicle fracture": "Musculoskeletal abnormality",
    "Calcification": "Other abnormality",
    "Other lesion": "Other abnormality",
    "Other diseases": "Other abnormality",
}
